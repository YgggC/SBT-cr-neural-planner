"""Neural lattice planner: physics-safe lattice + Safety Shield + PyTorch scorer."""

from pathlib import Path
from typing import Any, Optional, Union
import numpy as np
import torch

from src.common.lattice import LatticeRolloutBatch
from src.models.mlp_scorer import MLPTrajectoryScorer
from src.models.scene_encoder import AttentionTrajectoryScorer
from .lattice_rule import RuleLatticePlanner


def _select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NeuralLatticePlanner(RuleLatticePlanner):
    """
    Drop-in replacement for `RuleLatticePlanner` that scores feasible Frenet
    candidates with a trained PyTorch model (`MLPTrajectoryScorer`).
    """

    name: str = "neural_lattice"

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "checkpoints/mlp_scorer_v1.pt",
        device: str = "auto",
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.checkpoint_path = Path(checkpoint_path)
        self.device = _select_device(device)
        self.model: Optional[MLPTrajectoryScorer] = None
        self.feat_mean: Optional[np.ndarray] = None
        self.feat_std: Optional[np.ndarray] = None
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Neural checkpoint not found: {self.checkpoint_path}. "
                "Train first with scripts/train.py."
            )
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        cfg = ckpt.get("model_config", {})
        model_name = cfg.get("name", "mlp_scorer")
        if model_name == "scene_encoder":
            self.model = AttentionTrajectoryScorer(
                input_dim=int(cfg.get("input_dim", 24)),
                hidden_dim=int(cfg.get("hidden_dim", 128)),
                num_layers=int(cfg.get("num_layers", 2)),
                num_heads=int(cfg.get("num_heads", 4)),
                dropout=float(cfg.get("dropout", 0.1)),
            ).to(self.device)
        else:
            self.model = MLPTrajectoryScorer(
                input_dim=int(cfg.get("input_dim", 24)),
                hidden_dim=int(cfg.get("hidden_dim", 64)),
                num_layers=int(cfg.get("num_layers", 3)),
                dropout=float(cfg.get("dropout", 0.1)),
                use_context=bool(cfg.get("use_context", True)),
            ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
        self.feat_std = np.maximum(np.asarray(ckpt["feat_std"], dtype=np.float32), 1e-5)

    def score_candidates(
        self,
        features: np.ndarray,
        feasible_mask: np.ndarray,
        batch: LatticeRolloutBatch,
    ) -> np.ndarray:
        norm_feats = (features.astype(np.float32) - self.feat_mean) / self.feat_std
        norm_feats = np.clip(norm_feats, -10.0, 10.0)
        x = torch.from_numpy(norm_feats).unsqueeze(0).to(self.device)
        m = torch.from_numpy(feasible_mask.astype(bool)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x, m)[0].detach().cpu().numpy()
        return logits.astype(np.float64)
