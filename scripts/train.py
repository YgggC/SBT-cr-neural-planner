"""Device-agnostic (CUDA GPU / MPS / CPU) trainer for trajectory scorers.

Supports:
- V1 MLPTrajectoryScorer (with masked candidate context pooling)
- V2 AttentionTrajectoryScorer (Set-Transformer across candidates, CUDA GPU ready)
- Soft-target listwise KL/Cross-Entropy loss over safe candidates
- Automatic AMP mixed precision on CUDA GPU
- Train-only feature standardization saved inside the checkpoint

Usage:
    python scripts/train.py --config configs/model.yaml --train data/processed/train.npz --val data/processed/val.npz
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml

from src.models.mlp_scorer import MLPTrajectoryScorer
from src.models.scene_encoder import AttentionTrajectoryScorer


def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {
            "features": d["features"].astype(np.float32),
            "feasible_mask": d["feasible_mask"].astype(bool),
            "target_idx": d["target_idx"].astype(np.int64),
            "ade_errors": d["ade_errors"].astype(np.float32),
            "sample_weights": (
                d["sample_weights"].astype(np.float32)
                if "sample_weights" in d
                else np.ones(len(d["target_idx"]), dtype=np.float32)
            ),
        }


def compute_norm_stats(features: np.ndarray, feasible_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    valid_feats = features[feasible_mask]
    if len(valid_feats) == 0:
        d = features.shape[-1]
        return np.zeros(d, dtype=np.float32), np.ones(d, dtype=np.float32)
    mean = valid_feats.mean(axis=0).astype(np.float32)
    std = np.maximum(valid_feats.std(axis=0).astype(np.float32), 1e-4)
    return mean, std


def soft_listwise_loss(
    logits: torch.Tensor,
    ade_errors: torch.Tensor,
    feasible_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    tau: float = 0.6,
) -> torch.Tensor:
    """
    Soft-target cross-entropy over feasible candidates (AMP & autograd safe):
        target_p = softmax(-ade_errors / tau) masked to feasible_mask.
    """
    logits_f = logits.float()
    ade_f = ade_errors.float()
    neg_big = -1e9

    safe_ade = torch.where(feasible_mask, ade_f, torch.zeros_like(ade_f))
    target_logits = torch.where(feasible_mask, -safe_ade / tau, torch.full_like(safe_ade, neg_big))
    target_p = F.softmax(target_logits, dim=-1)

    safe_logits = torch.where(feasible_mask, logits_f, torch.full_like(logits_f, neg_big))
    log_p = F.log_softmax(safe_logits, dim=-1)
    per_sample = -(target_p * log_p).sum(dim=-1)
    denom = sample_weights.float().sum().clamp(min=1e-6)
    return (per_sample * sample_weights.float()).sum() / denom


def build_model(model_cfg: dict) -> nn.Module:
    name = model_cfg.get("name", "mlp_scorer")
    if name == "scene_encoder":
        return AttentionTrajectoryScorer(
            input_dim=int(model_cfg.get("input_dim", 24)),
            hidden_dim=int(model_cfg.get("hidden_dim", 128)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    return MLPTrajectoryScorer(
        input_dim=int(model_cfg.get("input_dim", 24)),
        hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        num_layers=int(model_cfg.get("num_layers", 3)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        use_context=bool(model_cfg.get("use_context", True)),
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tau: float,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    top1_hits = 0
    sel_ade_sum = 0.0
    oracle_ade_sum = 0.0

    with torch.no_grad():
        for feats, mask, tgt, ade, w in loader:
            feats = feats.to(device)
            mask = mask.to(device)
            tgt = tgt.to(device)
            ade = ade.to(device)
            w = w.to(device)

            logits = model(feats, mask)
            loss = soft_listwise_loss(logits, ade, mask, w, tau=tau)

            bs = feats.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs

            pred = logits.argmax(dim=-1)
            top1_hits += int((pred == tgt).sum().item())
            idx = torch.arange(bs, device=device)
            sel_ade_sum += float(ade[idx, pred].sum().item())
            oracle_ade_sum += float(ade[idx, tgt].sum().item())

    n = max(total_n, 1)
    return {
        "loss": total_loss / n,
        "top1": top1_hits / n,
        "selected_err": sel_ade_sum / n,
        "oracle_err": oracle_ade_sum / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train trajectory scorer on pseudo-ego .npz data.")
    parser.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.npz"))
    parser.add_argument("--val", type=Path, default=Path("data/processed/val.npz"))
    parser.add_argument("--model", type=str, default=None, choices=["mlp_scorer", "scene_encoder"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-path", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    model_cfg = dict(cfg.get("model", {}))
    train_cfg = dict(cfg.get("training", {}))
    if args.model is not None:
        model_cfg["name"] = args.model
        if args.model == "scene_encoder":
            model_cfg.setdefault("hidden_dim", 128)
            model_cfg["hidden_dim"] = max(int(model_cfg["hidden_dim"]), 128)
            model_cfg["num_heads"] = 4
            model_cfg["num_layers"] = 2
    model_cfg.setdefault("use_context", True)

    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 40))
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 256))
    lr = float(args.lr if args.lr is not None else train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    seed = int(train_cfg.get("seed", 42))
    device = select_device(args.device or str(train_cfg.get("device", "auto")))
    save_path = Path(args.save_path or train_cfg.get("save_path", "checkpoints/mlp_scorer_v1.pt"))

    set_seed(seed)
    print(f"Device: {device} | Model: {model_cfg.get('name')} | Epochs: {epochs} | Batch: {batch_size}")

    tr = load_npz(args.train)
    va = load_npz(args.val)
    model_cfg["input_dim"] = int(tr["features"].shape[-1])

    feat_mean, feat_std = compute_norm_stats(tr["features"], tr["feasible_mask"])
    tr_x = np.clip((tr["features"] - feat_mean) / feat_std, -10.0, 10.0)
    va_x = np.clip((va["features"] - feat_mean) / feat_std, -10.0, 10.0)

    train_ds = TensorDataset(
        torch.from_numpy(tr_x),
        torch.from_numpy(tr["feasible_mask"]),
        torch.from_numpy(tr["target_idx"]),
        torch.from_numpy(tr["ade_errors"]),
        torch.from_numpy(tr["sample_weights"]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(va_x),
        torch.from_numpy(va["feasible_mask"]),
        torch.from_numpy(va["target_idx"]),
        torch.from_numpy(va["ade_errors"]),
        torch.from_numpy(va["sample_weights"]),
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)

    model = build_model(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    non_blocking = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_err = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for feats, mask, tgt, ade, w in train_loader:
            feats = feats.to(device, non_blocking=non_blocking)
            mask = mask.to(device, non_blocking=non_blocking)
            ade = ade.to(device, non_blocking=non_blocking)
            w = w.to(device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(feats, mask)
                loss = soft_listwise_loss(logits, ade, mask, w, tau=args.tau)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            bs = feats.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        val_m = evaluate(model, val_loader, device, tau=args.tau)
        tr_loss = tr_loss_sum / max(tr_n, 1)
        history.append({"epoch": epoch, "train_loss": tr_loss, **{f"val_{k}": v for k, v in val_m.items()}})

        marker = ""
        if not np.isnan(val_m["selected_err"]) and val_m["selected_err"] < best_val_err:
            best_val_err = val_m["selected_err"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg,
                    "feat_mean": feat_mean,
                    "feat_std": feat_std,
                    "epoch": epoch,
                    "val_metrics": val_m,
                },
                save_path,
            )
            marker = " *best*"

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or marker:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | tr_loss={tr_loss:.4f} | "
                f"val_loss={val_m['loss']:.4f} | top1={val_m['top1']*100:5.1f}% | "
                f"sel_err={val_m['selected_err']:.3f}m (oracle={val_m['oracle_err']:.3f}m){marker}"
            )

    hist_path = Path("outputs/train_history.json")
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Best checkpoint saved -> {save_path} (best val sel_err={best_val_err:.3f}m)")


if __name__ == "__main__":
    main()
