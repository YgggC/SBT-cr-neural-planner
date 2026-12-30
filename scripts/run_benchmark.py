"""CLI entry point: evaluate ReactivePlanner vs RuleLattice vs NeuralLattice.

Examples:
    python scripts/run_benchmark.py --planners reactive,rule_lattice,neural_lattice --render-gif
    python scripts/run_benchmark.py --raw-dir data/raw --random-sample 10 --seed 42
"""

import argparse
from pathlib import Path
from typing import Callable, Dict, List
import numpy as np
import yaml

from src.data.extract_human import discover_xml_files
from src.eval.benchmark import run_benchmark
from src.planners.lattice_rule import RuleLatticePlanner
from src.planners.reactive_baseline import ReactivePlannerAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark motion planners on CommonRoad scenarios.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--scenarios", nargs="*", default=None, help="Explicit XML paths to evaluate.")
    parser.add_argument("--random-sample", type=int, default=0, help="Randomly sample N scenarios (0 = all).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--planners", type=str, default="reactive,rule_lattice,neural_lattice")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mlp_scorer_v1.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--replan-freq", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--prediction-mode", type=str, default="oracle", choices=["oracle", "cv"])
    parser.add_argument("--render-gif", action="store_true")
    args = parser.parse_args()

    if args.scenarios:
        xml_paths: List[Path] = [Path(p) for p in args.scenarios]
    else:
        xml_paths = discover_xml_files(args.raw_dir, fallback_root=True)
    if not xml_paths:
        raise FileNotFoundError(f"No .xml scenarios found in {args.raw_dir} or repo root.")

    if args.random_sample and args.random_sample < len(xml_paths):
        rng = np.random.default_rng(args.seed)
        chosen = sorted(rng.choice(len(xml_paths), size=args.random_sample, replace=False))
        xml_paths = [xml_paths[i] for i in chosen]

    lat_cfg = {}
    if args.config.exists():
        with open(args.config, "r", encoding="utf-8") as f:
            lat_cfg = (yaml.safe_load(f) or {}).get("lattice", {})
    horizon_steps = int(lat_cfg.get("horizon_steps", 20))
    max_lat_accel = float(lat_cfg.get("max_lat_accel", 4.0))
    hard_lat_accel = float(lat_cfg.get("hard_lat_accel", 8.0))

    requested = [p.strip() for p in args.planners.split(",") if p.strip()]
    factories: Dict[str, Callable[[], object]] = {}
    for pname in requested:
        if pname == "reactive":
            factories[pname] = lambda: ReactivePlannerAdapter()
        elif pname == "rule_lattice":
            factories[pname] = lambda: RuleLatticePlanner(
                horizon_steps=horizon_steps,
                replanning_frequency=args.replan_freq,
                max_lat_accel=max_lat_accel,
                hard_lat_accel=hard_lat_accel,
                prediction_mode=args.prediction_mode,
            )
        elif pname == "neural_lattice":
            if not args.checkpoint.exists():
                print(f"[warn] Skipping neural_lattice: checkpoint {args.checkpoint} not found.")
                continue
            from src.planners.neural_lattice import NeuralLatticePlanner
            ckpt = args.checkpoint
            factories[pname] = lambda ckpt=ckpt: NeuralLatticePlanner(
                checkpoint_path=ckpt,
                device="cpu",
                horizon_steps=horizon_steps,
                replanning_frequency=args.replan_freq,
                max_lat_accel=max_lat_accel,
                hard_lat_accel=hard_lat_accel,
                prediction_mode=args.prediction_mode,
            )
        else:
            raise ValueError(f"Unknown planner: {pname}")

    run_benchmark(
        xml_paths=xml_paths,
        planner_factories=factories,
        out_dir=args.out_dir,
        replan_freq=args.replan_freq,
        max_steps_cap=args.max_steps,
        render_gif=args.render_gif,
    )


if __name__ == "__main__":
    main()
