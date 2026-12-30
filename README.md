# SBT-cr-neural-planner

A modular **CommonRoad** closed-loop motion-planning framework comparing:
1. **`ReactivePlannerAdapter`** — TUM CommonRoad `ReactivePlanner` baseline
2. **`RuleLatticePlanner`** — Physics-safe Frenet lattice + hard Safety Shield + hand-crafted cost weights (ablation baseline)
3. **`NeuralLatticePlanner`** — Identical physics-safe lattice & Safety Shield + learned PyTorch trajectory scorer (**V1 MLP** with context pooling / **V2 Set-Transformer**)

---

## 1. Design Philosophy & Architecture

Instead of regressing raw steering/acceleration controls end-to-end (which easily fails under covariate shift on unseen roads), this project separates **hard safety & feasibility** from **human-like preference scoring**:

```text
CommonRoad Scenario (.xml) + PlanningProblem
   │
   ├─► SmoothFrenet (cubic spline + Savitzky-Golay smoothing, κ(s), v_curv)
   ├─► MapContext   (same-direction lanelet corridor [d_right, d_left], legal targets)
   │
   ▼
FrenetLatticeGenerator
   │  • Lateral:  quintic polynomials to legal lane centers + lane-width-scaled ±nudge
   │  • Longitudinal: quartic velocity-keeping polynomials (0 stop .. curvature-capped v_cap)
   │  • Rollout:  K <= 60 candidates over H=20 steps (T=2.0s, dt=0.1s)
   ▼
SafetyShield (Hard Filter BEFORE scoring)
   │  1. Exact 2D SAT Oriented Bounding Box (OBB) collision check + safety margins
   │  2. Legal same-direction corridor bounds check (prevents oncoming/off-road)
   │  3. Heading alignment check (|yaw - ref_yaw| <= 85°)
   │  4. Physical acceleration bounds (|a_lat| <= 8.0 m/s², |a_lon| <= 9.0 m/s²)
   │
   ├─► [If feasible set non-empty]
   │      └─► 24-dim Ego/Frenet Relative Feature Extractor
   │            ├─ RuleLatticePlanner   ─► _compute_rule_scores()
   │            └─ NeuralLatticePlanner ─► V1 MLPTrajectoryScorer / V2 AttentionTrajectoryScorer
   │                  └─► argmax(score) ─► Execute with replanning_frequency=3
   │
   └─► [If all candidates rejected -> Two-Tier Fallback]
          1. Try smooth in-lane emergency stop (-6.0 m/s²) if collision-free & on-road
          2. Otherwise pick least-unsafe candidate (on-road/right-way, max time-to-collision, min speed)
```

### Why `NeuralLatticePlanner` Inherits from `RuleLatticePlanner`
`NeuralLatticePlanner` subclasses `RuleLatticePlanner` and **only overrides `score_candidates(features, feasible_mask, batch)`**. Both planners share identical reference-line smoothing, candidate sampling, obstacle box extraction, safety filtering, 24-dim feature computation, and closed-loop stepping. This guarantees a clean **1-to-1 ablation** between hand-crafted weights and learned neural scoring.

---

## 2. Core Modules & Implementation Details

### 2.1 Reference Line & Map Corridor (`src/common/frenet.py`, `src/common/map_utils.py`)
- **`SmoothFrenet`**: Raw CommonRoad lanelet centerlines often have piecewise-linear kinks at stitching boundaries. `SmoothFrenet` resamples the reference path uniformly (`resample_ds=1.5 m`), fits a natural cubic spline, and applies Savitzky-Golay smoothing (`smooth_window=9`) to produce continuous heading `yaw(s)` and curvature `kappa(s)`.
  - State conversion `world_state_to_frenet()` uses the exact `(1 - kappa * d)` arc-length scaling factor.
  - Comfort-aware curvature speed limit: $v_{\text{curv}}(s) = \min\left(\sqrt{a_{\text{lat,max}} / |\kappa(s)|},\, v_{\max}\right)$.
- **`MapContext`**: Pre-samples the `LaneletNetwork` along `s` (`sample_ds=4.0 m`). At each sample, it walks `adj_left_same_direction` and `adj_right_same_direction` chains to compute the legal drivable corridor `[d_right_bound, d_left_bound]`, legal lane-center targets (`legal_lane_targets()`), and forward BFS distance to lane termination (`lane_end_distance()`).

### 2.2 Lattice Generation & 24-Dim Features (`src/common/lattice.py`)
- **Trajectory Rollouts**: Combines `_quintic_lateral` (matching $d_0, \dot{d}_0, \ddot{d}_0 \to d_1, 0, 0$) and `_quartic_longitudinal` (matching $s_0, \dot{s}_0, \ddot{s}_0 \to v_1, 0$, with monotonic clamping if speed hits 0). Lateral in-lane avoidance nudges scale with local lane width: `clip(0.24 * lane_width, 0.35, 0.9)`.
- **24-Dim Ego/Frenet Relative Features (`FEATURE_NAMES`)** — intentionally excludes global `(x, y)` coordinates for cross-city generalization:
  - **Kinematics & Comfort (7)**: `v_end`, `v_mean`, `v_end_minus_des`, `max_abs_a_lon`, `max_abs_a_lat`, `rms_jerk`, `abs_d_end`
  - **Progress & Geometry (5)**: `delta_s`, `abs_yaw_err_end`, `is_lane_change`, `max_abs_kappa`, `v_end_minus_curv_limit`
  - **Interaction & Safety Margins (8)**: `min_dist_all` (computed via 3-disk ego envelope against each obstacle's local oriented box), `min_ttc_front` (using exact `ObstacleBox.v` from `t=0`), `min_dist_front`, `min_dist_rear_after_lc`, `rel_v_rear_after_lc`, `min_dist_side`, `min_dist_lat_to_lead`, `interaction_flag`
  - **Road Boundaries & Topology (4)**: `min_dist_left_bound`, `min_dist_right_bound`, `lane_ends_soon_dist`, `d_end_signed_rel`

### 2.3 Hard Safety Shield (`src/common/safety_shield.py`)
- `SafetyShield.check_candidates()` evaluates all $K$ candidates vectorized over all $H+1$ steps using circle broadphase + exact 2D Separating Axis Theorem (`_obb_overlap_batch`) with margins (`margin_lon=0.25 m`, `margin_lat=0.15 m`).
- Supports two obstacle prediction modes in closed-loop evaluation (`prediction_mode`):
  - **`oracle`**: Reads future obstacle states `t0 + k` from the CommonRoad `TrajectoryPrediction` (comparable to `ReactivePlanner`'s default use of scenario predictions).
  - **`cv`**: Causal constant-velocity extrapolation from the `t0` obstacle snapshot (`extrapolate_boxes_cv`), testing true reactive behavior without future leakage.

### 2.4 Neural Scorers & Training (`src/models/`, `src/data/extract_human.py`, `scripts/train.py`)
- **Pseudo-Ego Offline Data Extraction (`src/data/extract_human.py`)**:
  - CommonRoad `_T-1` scenarios typically lack a recorded human trajectory for the planning problem ego, so each valid `DynamicObstacle` is treated sequentially as a pseudo-ego (while removed from the obstacle list for its own rollout).
  - Uses the vehicle's 80th-percentile trajectory speed (floored at 10 m/s, clipped to `[6.0, 33.3]` m/s) as `desired_v`, filters noisy physics/raw collisions, and measures `ADE + 0.5 * FDE` against the vehicle's real 2.0 s future.
  - Strictly splits `train.npz` and `val.npz` by `map_prefix` (city/highway prefix) to prevent frame/map leakage.
- **Model Variants**:
  - **V1 `MLPTrajectoryScorer`** (`14,465` params): Encodes each candidate `h = encoder(x)`, computes feasible-set masked mean pooling `ctx`, and scores `[h, h - ctx]` so every candidate is judged relative to alternatives in the same frame.
  - **V2 `AttentionTrajectoryScorer`** (`268,545` params): Pre-norm Set-Transformer (`TransformerEncoder`) attending directly across all feasible candidates (`src_key_padding_mask = ~feasible_mask`).
- **Training Loss (`soft_listwise_loss`)**: Minimizes KL/cross-entropy against soft target probabilities $p_k \propto \exp(-\text{err}_k / \tau)$ ($\tau = 0.6$) masked strictly to `feasible_mask`, using training-only feature standardization (`feat_mean`, `feat_std`) saved inside each checkpoint.

---

## 3. Project Layout

```text
SBT-cr-neural-planner/
├── configs/
│   └── model.yaml                        # Model, training & lattice configuration
├── data/
│   ├── download_manifest.json            # 72 German _T-* scenarios metadata & split
│   ├── raw/                              # 61 training/val CommonRoad .xml scenarios
│   ├── test_blind/                       # 12 held-out unseen map-prefix .xml scenarios
│   └── processed/                        # Cached train.npz / val.npz / all.npz (70,718 frames)
├── src/
│   ├── common/                           # SmoothFrenet, MapContext, FrenetLatticeGenerator, SafetyShield
│   ├── data/                             # extract_human.py (pseudo-ego), extract_synth.py (TODO)
│   ├── models/                           # mlp_scorer.py (V1), scene_encoder.py (V2)
│   ├── planners/                         # reactive_baseline.py, lattice_rule.py, neural_lattice.py
│   └── eval/                             # metrics.py, benchmark.py, render_gif.py
├── scripts/
│   ├── download_scenarios.py             # Diverse German scenario downloader w/ blind split
│   ├── train.py                          # CUDA / MPS / CPU trainer (soft listwise loss + AMP)
│   └── run_benchmark.py                  # Multi-planner CLI evaluator
├── notebooks/
│   ├── 01_rule_vs_neural_lattice.ipynb   # Step-by-step planner anatomy & closed-loop profile
│   ├── 02_pseudo_ego_and_training.ipynb  # Pseudo-ego extraction, V1 vs V2 curves & BC diagnosis
│   └── 03_benchmark_and_random_eval.ipynb# Blind-test summary, GIF gallery & custom scenario runner
├── tests/
│   └── test_core.py                      # Unit tests (Frenet, features, SafetyShield, models)
├── checkpoints/                          # mlp_scorer_v1.pt & scene_encoder_v2.pt
└── outputs/                              # Blind benchmark CSV/JSONs, training histories, GIFs
```

---

## 4. Quickstart & Commands

### Setup & Tests
```bash
uv venv .venv --python 3.11
uv pip install -e . pytest --python .venv/bin/python
.venv/bin/pytest -v tests/test_core.py
```

### Data Extraction & Training
```bash
# Extract pseudo-ego features from data/raw/ with strict map-prefix split
.venv/bin/python -m src.data.extract_human --raw-dir data/raw --out-dir data/processed --stride 2

# Train V1 MLP Scorer
.venv/bin/python scripts/train.py --config configs/model.yaml --model mlp_scorer --epochs 40 --save-path checkpoints/mlp_scorer_v1.pt

# Train V2 Attention Scorer (CUDA GPU recommended)
.venv/bin/python scripts/train.py --config configs/model.yaml --model scene_encoder --epochs 60 --save-path checkpoints/scene_encoder_v2.pt
```

### Closed-Loop Blind Evaluation & GIF Generation
```bash
# Evaluate on held-out unseen maps (oracle or causal cv prediction mode)
.venv/bin/python scripts/run_benchmark.py \
  --raw-dir data/test_blind \
  --planners reactive,rule_lattice,neural_lattice \
  --checkpoint checkpoints/scene_encoder_v2.pt \
  --prediction-mode oracle \
  --replan-freq 3 \
  --render-gif
```

---

## 5. Verified Benchmark Summary (12 Unseen Blind Maps)

Dataset extracted from 61 German `_T-1` scenarios: **70,718 frames** (`58,891` train across 18 map prefixes / `11,827` val across 5 unseen map prefixes).
- **Offline Val Metrics** (`oracle_err = 0.337 m`):
  - **V1 MLP**: `val_top1 = 89.6%`, `val_sel_err = 0.455 m`
  - **V2 Set-Transformer**: `val_top1 = 90.2%`, `val_sel_err = 0.456 m`

### Closed-Loop Evaluation on `data/test_blind/` (`n=12` unseen maps)

| Mode | Planner | Success (Goal+Safe) | Safe Complete | Collision | Off-road | Plan Failed | Avg Speed | Mean Max `\|a_lat\|` | Mean Step Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle | `reactive` (original) | 8.3% | 8.3% | 33.3% | 0.0% | 66.7% | 5.80 m/s | 0.15 m/s² | 25.0 ms |
| Oracle | `reactive_upgraded` (`smooth_ref` + drop `kappa_dot`) | 58.3% | 58.3% | 25.0% | 25.0% | 16.7% | **5.74 m/s** | 6.93 m/s² | 23.1 ms |
| Oracle | `rule_lattice` | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | 5.32 m/s | **4.60 m/s²** | **1.8 ms** |
| Oracle | `neural_v1` (MLP) | 91.7% | 91.7% | 8.3% | **0.0%** | **0.0%** | 4.86 m/s | 4.61 m/s² | 2.9 ms |
| Oracle | `neural_v2` (Transformer) | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | 5.53 m/s | 4.98 m/s² | 3.0 ms |
| Causal CV | `rule_lattice` | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **5.21 m/s** | **4.59 m/s²** | **1.9 ms** |
| Causal CV | `neural_v1` (MLP) | 83.3% | 83.3% | 16.7% | **0.0%** | **0.0%** | 4.52 m/s | 4.46 m/s² | 2.7 ms |
| Causal CV | `neural_v2` (Transformer) | 83.3% | 83.3% | 16.7% | **0.0%** | **0.0%** | 4.97 m/s | 4.74 m/s² | 2.8 ms |

### Result Analysis & Failure Diagnostics
- **Original vs. Upgraded `ReactivePlanner`**:
  1. The original `ReactivePlanner` fails at `t = 0.0s` on 7/12 blind scenarios: 6 tight intersections/roundabouts fail `kappa_dot` / `kappa` kinematic checks (`540/540` rejected with no fallback), and `DEU_BadWaldsee-1_2_T-1` throws `CurvilinearProjectionDomainLateralError` on the unsmoothed polyline.
  2. Upgrading `ReactivePlanner` (`smooth_ref=True` via `SmoothFrenet` + dropping `kappa_dot`) improves success from **8.3% → 58.3%**. However, compared to our Lattice planners, it still suffers **25.0% collision + off-road** (fixed `d ∈ [-4, 4]` sampling ignores `MapContext` corridor bounds), **16.7% planning failure**, extreme lateral acceleration (`27.41 m/s²` on `DEU_BadWaldsee-4_1`), and **7.7–12.8× slower** runtime (`23.1 ms` vs `1.8–3.0 ms`).
- **Rule vs. Neural Scorers**:
  - Under Oracle predictions, `Neural V2` (Set-Transformer) matches `RuleLattice` at **100.0% success / 0% collision** with slightly higher speed (`5.53` vs `5.32 m/s`), while `Neural V1` stalls into a conservative collision on `DEU_Damme-28_1_T-1` (`v = 1.00 m/s`, `fb = 8`).
  - Under Causal CV predictions, `RuleLattice` stays at **100.0%**, whereas both offline-BC neural models drop to **83.3%** due to low-speed conservative bias in the training pool (`69.1%` of training targets have `v_end < 2.0 m/s`).

---

## 6. Interactive Notebooks

- **[notebooks/01_rule_vs_neural_lattice.ipynb](notebooks/01_rule_vs_neural_lattice.ipynb)** — Step-by-step dissection of `SmoothFrenet`, `MapContext`, lattice generation, `SafetyShield` filtering & fallback, 24-dim features, single-frame Rule vs V1 vs V2 scoring, closed-loop speed profiles, and embedded comparison GIFs.
- **[notebooks/02_pseudo_ego_and_training.ipynb](notebooks/02_pseudo_ego_and_training.ipynb)** — Map-prefix split verification, single-frame Pseudo-Ego visualization, V1 vs V2 training curves, and diagnosis of behavioral-cloning low-speed bias.
- **[notebooks/03_benchmark_and_random_eval.ipynb](notebooks/03_benchmark_and_random_eval.ipynb)** — Full blind-test metrics & heatmaps, comparison GIF gallery, and a plug-and-play sandbox cell to test any new or random CommonRoad `.xml` scenarios.
