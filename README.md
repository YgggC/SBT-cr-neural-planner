# SBT-cr-neural-planner

A modular **CommonRoad** motion-planning project comparing:
1. **`ReactivePlanner`** (TUM CommonRoad baseline)
2. **`RuleLatticePlanner`** (ablation: physics-safe lattice + hand-crafted costs)
3. **`NeuralLatticePlanner`** (physics-safe lattice + Safety Shield + lightweight PyTorch trajectory scorer)

## Architecture

```text
CommonRoad Scenario (.xml)
   └─> Smooth Frenet + Lanelet Topology + Curvature Speed Limit
         └─> Candidate Trajectory Lattice (e.g. 36 Frenet rollouts)
               └─> Hard Safety Shield (collision / wrong-way / max a_lat filter)
                     └─> Neural Scorer (PyTorch MLP V1 / Attention V2)
                           └─> Best Safe Trajectory (fallback: smooth in-lane stop)
```

## Project Layout

```text
SBT-cr-neural-planner/
├── configs/
│   ├── scenarios.yaml        # Train / val / test CommonRoad scenario IDs
│   └── model.yaml            # Model & training configuration (CPU / MPS / CUDA)
├── data/
│   ├── raw/                  # Downloaded CommonRoad .xml scenarios (gitignored)
│   └── processed/            # Cached .npz feature datasets (gitignored)
├── src/
│   ├── common/               # Smooth Frenet projection, lanelet utils, safety shield
│   ├── data/                 # Human-demo (_T-1) & synthetic extreme-case extractors
│   ├── models/               # V1 MLP scorer (local) & V2 vectorized encoder (GPU)
│   ├── planners/             # Reactive baseline, rule lattice ablation, neural lattice
│   └── eval/                 # Metrics, multi-planner benchmark, side-by-side GIFs
├── scripts/
│   ├── train.py              # Device-agnostic training script (cuda / mps / cpu)
│   └── run_benchmark.py      # Evaluate all planners across held-out test scenarios
├── checkpoints/              # Saved lightweight .pt weights
└── outputs/                  # Benchmark tables, plots, and comparison GIFs
```

## Benchmark Test Suite (Held-Out)

- `ZAM_Over-1_1` — Baseline highway overtaking (premature merge-back check)
- `DEU_A9-2_1_T-1` — German Autobahn A9 multi-lane driving
- `USA_US101-8_1_T-1` — Dense US-101 highway traffic (NGSIM)
- `ZAM_Zip-1_1_T-1` — Zipper merge / lane drop gap selection
- `DEU_Muc-3_1_T-1` — Urban Munich road network
- `ZAM_Tjunction-1_1_T-1` — Unsignalized T-junction turning & yielding

## Workflow

1. **Local (Apple Silicon / CPU):** Build physics base, extract `.npz` features from CommonRoad `_T-1` scenarios, train V1 `mlp_scorer`, and run closed-loop comparisons vs `ReactivePlanner`.
2. **Optional GPU Scaling:** Push cached `data/processed/*.npz` + `scripts/train.py` to a CUDA GPU to train larger V2 `scene_encoder` models or run multi-round DAgger iterations.
