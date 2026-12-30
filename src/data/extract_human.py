"""Extract pseudo-ego training pairs from real CommonRoad _T-1 scenarios.

Usage:
    python -m src.data.extract_human --raw-dir data/raw --out-dir data/processed
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import yaml

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import DynamicObstacle

from src.common.frenet import SmoothFrenet
from src.common.lattice import FrenetLatticeGenerator, NUM_FEATURES
from src.common.map_utils import MapContext, extract_reference_path_for_trajectory
from src.common.safety_shield import SafetyShield, get_obstacle_boxes_at_step


def map_prefix(scenario_id: str) -> str:
    """Extract city/map prefix to prevent leakage across splits (e.g. DEU_A9-1 -> DEU_A9)."""
    return scenario_id.split("-")[0]


def discover_xml_files(raw_dir: Path, fallback_root: bool = True) -> List[Path]:
    files = sorted(raw_dir.glob("*.xml")) if raw_dir.exists() else []
    if not files and fallback_root:
        files = sorted(Path(".").glob("*.xml"))
    return files


def _obstacle_state_arrays(obs: DynamicObstacle) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return (time_steps, xy, yaw, v, a) arrays for a DynamicObstacle."""
    if obs.prediction is None or not isinstance(obs.prediction, TrajectoryPrediction):
        return None
    states = [obs.initial_state] + list(obs.prediction.trajectory.state_list)
    if len(states) < 4:
        return None

    ts = np.array([int(s.time_step) for s in states], dtype=np.int64)
    # Require contiguous time steps (no missing frame jumps)
    if np.any(np.diff(ts) != 1):
        return None

    xy = np.array([[float(s.position[0]), float(s.position[1])] for s in states], dtype=np.float64)
    yaw = np.array([float(getattr(s, "orientation", 0.0)) for s in states], dtype=np.float64)
    v = np.array([float(getattr(s, "velocity", 0.0)) for s in states], dtype=np.float64)
    a = np.array([float(getattr(s, "acceleration", 0.0)) for s in states], dtype=np.float64)
    return ts, xy, yaw, v, a


def extract_from_scenario(
    xml_path: Path,
    horizon_steps: int = 20,
    stride: int = 2,
    max_candidates: int = 60,
    max_lat_accel: float = 4.0,
    hard_lat_accel: float = 8.0,
    max_expert_err: float = 2.8,
) -> Dict[str, List]:
    """Extract pseudo-ego samples from one CommonRoad XML scenario."""
    scenario, _ = CommonRoadFileReader(str(xml_path)).open()
    dt = float(scenario.dt)
    sc_id = str(scenario.scenario_id)

    samples = {
        "features": [],
        "feasible_mask": [],
        "target_idx": [],
        "ade_errors": [],
        "sample_weights": [],
        "scenario_id": [],
        "vehicle_id": [],
        "is_interaction": [],
    }

    dyn_obstacles = list(scenario.dynamic_obstacles)
    if not dyn_obstacles:
        print(f"  [skip] {sc_id}: 0 dynamic obstacles")
        return samples

    stats = {
        "vehicles": 0,
        "frames_total": 0,
        "skip_phys": 0,
        "skip_coll": 0,
        "skip_infeas": 0,
        "skip_err": 0,
        "kept": 0,
    }

    # Pre-cache obstacle boxes once per scenario across all relevant time steps
    all_t_min: Optional[int] = None
    all_t_max: Optional[int] = None
    parsed_list = []
    for obs in dyn_obstacles:
        parsed = _obstacle_state_arrays(obs)
        if parsed is None:
            continue
        ts_o = parsed[0]
        if len(ts_o) < horizon_steps + 2:
            continue
        parsed_list.append((obs, parsed))
        t_lo, t_hi = int(ts_o[0]), int(ts_o[-1])
        all_t_min = t_lo if all_t_min is None else min(all_t_min, t_lo)
        all_t_max = t_hi if all_t_max is None else max(all_t_max, t_hi)

    scenario_box_cache: Dict[int, List] = {}
    if all_t_min is not None and all_t_max is not None:
        for t_val in range(all_t_min, all_t_max + 1):
            scenario_box_cache[t_val] = get_obstacle_boxes_at_step(scenario.obstacles, t_val)

    for obs, parsed in parsed_list:
        ts, xy, yaw, v, a = parsed

        # Smooth vehicle dimensions
        if isinstance(obs.obstacle_shape, Rectangle):
            ego_len = float(obs.obstacle_shape.length)
            ego_wid = float(obs.obstacle_shape.width)
        else:
            ego_len, ego_wid = 4.5, 1.8

        # Build route-aligned reference path for this vehicle
        ref_path = extract_reference_path_for_trajectory(scenario.lanelet_network, xy, yaw)
        if ref_path is None:
            continue
        try:
            frenet = SmoothFrenet(ref_path, resample_ds=1.5, smooth_window=9)
        except ValueError:
            continue

        map_ctx = MapContext(scenario.lanelet_network, frenet)
        generator = FrenetLatticeGenerator(
            dt=dt,
            horizon_steps=horizon_steps,
            max_lat_accel=max_lat_accel,
            ego_width=ego_wid,
            ego_length=ego_len,
            max_candidates=max_candidates,
        )
        shield = SafetyShield(
            ego_length=ego_len,
            ego_width=ego_wid,
            hard_lat_accel=hard_lat_accel,
        )

        # Estimate longitudinal & lateral accel smoothly for filtering noisy recordings
        yaw_u = np.unwrap(yaw)
        a_lon_est = np.gradient(v, dt)
        a_lat_est = v * np.gradient(yaw_u, dt)
        # Use 80th percentile trajectory speed as desired cruise speed (avoids v[0]=0 bias)
        desired_v = float(np.clip(max(float(np.percentile(v, 80)), 10.0), 6.0, 33.3))

        stats["vehicles"] += 1
        s_hint = None
        ego_obs_id = int(obs.obstacle_id)

        # Reuse scenario-level box cache with ego removed
        box_cache: Dict[int, List] = {
            t_val: [b for b in scenario_box_cache.get(t_val, []) if b.obstacle_id != ego_obs_id]
            for t_val in range(int(ts[0]), int(ts[-1]) + 1)
        }

        for idx in range(0, len(ts) - horizon_steps, stride):
            stats["frames_total"] += 1
            t0 = int(ts[idx])
            sl = slice(idx, idx + horizon_steps + 1)

            # Filter unphysical tracking noise in expert future window
            if np.max(np.abs(a_lon_est[sl])) > 8.5 or np.max(np.abs(a_lat_est[sl])) > 8.5:
                stats["skip_phys"] += 1
                continue

            obs_per_step = [box_cache.get(t0 + k, []) for k in range(horizon_steps + 1)]

            # Filter expert frames that collide in raw data
            if shield.check_single_trajectory_collision(xy[sl, 0], xy[sl, 1], yaw_u[sl], obs_per_step):
                stats["skip_coll"] += 1
                continue

            s0, s0_d, s0_dd, d0, d0_d, d0_dd = frenet.world_state_to_frenet(
                float(xy[idx, 0]),
                float(xy[idx, 1]),
                float(yaw_u[idx]),
                float(v[idx]),
                float(a_lon_est[idx]),
                s_hint=s_hint,
            )
            s_hint = s0

            batch = generator.generate(
                s0, s0_d, s0_dd, d0, d0_d, d0_dd,
                desired_v=desired_v,
                frenet=frenet,
                map_ctx=map_ctx,
            )
            feasible, _ = shield.check_candidates(
                batch.x, batch.y, batch.yaw, batch.d, batch.s,
                batch.a_lon, batch.a_lat, frenet, map_ctx, obs_per_step,
            )
            if not np.any(feasible):
                stats["skip_infeas"] += 1
                continue

            # ADE + 0.5 * FDE against true future expert positions
            ex = xy[sl, 0][None, :]
            ey = xy[sl, 1][None, :]
            step_err = np.hypot(batch.x - ex, batch.y - ey)
            ade = np.mean(step_err[:, 1:], axis=1)
            fde = step_err[:, -1]
            comb_err = ade + 0.5 * fde
            comb_err_masked = np.where(feasible, comb_err, np.inf)

            best_idx = int(np.argmin(comb_err_masked))
            best_err = float(comb_err_masked[best_idx])
            if best_err > max_expert_err:
                stats["skip_err"] += 1
                continue

            feats = generator.extract_features(
                batch, desired_v, frenet, map_ctx, obs_per_step, s_hint=s0
            )

            # Pad to fixed max_candidates
            k_curr = feats.shape[0]
            pad_feats = np.zeros((max_candidates, NUM_FEATURES), dtype=np.float32)
            pad_mask = np.zeros((max_candidates,), dtype=bool)
            pad_err = np.full((max_candidates,), np.inf, dtype=np.float32)
            pad_feats[:k_curr] = feats
            pad_mask[:k_curr] = feasible
            pad_err[:k_curr] = comb_err_masked.astype(np.float32)

            # Upweight interactive, lane-change, and braking maneuvers
            is_lc = bool(feats[best_idx, 9] > 0.5)
            is_int = bool(np.any(feats[feasible, 19] > 0.5))
            is_brake = bool(v[idx + horizon_steps] < max(0.0, v[idx] - 2.5))
            weight = 1.0
            if is_lc:
                weight += 1.5
            if is_int:
                weight += 1.0
            if is_brake:
                weight += 1.0

            samples["features"].append(pad_feats)
            samples["feasible_mask"].append(pad_mask)
            samples["target_idx"].append(best_idx)
            samples["ade_errors"].append(pad_err)
            samples["sample_weights"].append(weight)
            samples["scenario_id"].append(sc_id)
            samples["vehicle_id"].append(int(obs.obstacle_id))
            samples["is_interaction"].append(is_int)
            stats["kept"] += 1

    print(
        f"  [done] {sc_id}: veh={stats['vehicles']} total={stats['frames_total']} "
        f"kept={stats['kept']} (phys={stats['skip_phys']} coll={stats['skip_coll']} "
        f"infeas={stats['skip_infeas']} err={stats['skip_err']})"
    )
    return samples


def _save_npz(path: Path, data: Dict[str, np.ndarray], idx: np.ndarray) -> None:
    np.savez_compressed(
        path,
        features=data["features"][idx],
        feasible_mask=data["feasible_mask"][idx],
        target_idx=data["target_idx"][idx],
        ade_errors=data["ade_errors"][idx],
        sample_weights=data["sample_weights"][idx],
        scenario_id=data["scenario_id"][idx],
        vehicle_id=data["vehicle_id"][idx],
        is_interaction=data["is_interaction"][idx],
    )
    print(f"Saved {len(idx)} samples -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pseudo-ego training data from CommonRoad XMLs.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument("--max-expert-err", type=float, default=2.8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = {}
    if args.config.exists():
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    lat_cfg = cfg.get("lattice", {})
    horizon_steps = int(lat_cfg.get("horizon_steps", 20))
    max_lat_accel = float(lat_cfg.get("max_lat_accel", 4.0))
    hard_lat_accel = float(lat_cfg.get("hard_lat_accel", 8.0))

    xml_files = discover_xml_files(args.raw_dir, fallback_root=True)
    if not xml_files:
        raise FileNotFoundError(f"No .xml scenarios found in {args.raw_dir} or repo root.")

    print(f"Found {len(xml_files)} XML scenarios: {[p.name for p in xml_files]}")
    merged = {
        "features": [],
        "feasible_mask": [],
        "target_idx": [],
        "ade_errors": [],
        "sample_weights": [],
        "scenario_id": [],
        "vehicle_id": [],
        "is_interaction": [],
    }
    for xp in xml_files:
        part = extract_from_scenario(
            xp,
            horizon_steps=horizon_steps,
            stride=args.stride,
            max_candidates=args.max_candidates,
            max_lat_accel=max_lat_accel,
            hard_lat_accel=hard_lat_accel,
            max_expert_err=args.max_expert_err,
        )
        for k in merged:
            merged[k].extend(part[k])

    n_total = len(merged["target_idx"])
    if n_total == 0:
        raise RuntimeError("No valid pseudo-ego samples were extracted.")

    data = {
        "features": np.asarray(merged["features"], dtype=np.float32),
        "feasible_mask": np.asarray(merged["feasible_mask"], dtype=bool),
        "target_idx": np.asarray(merged["target_idx"], dtype=np.int64),
        "ade_errors": np.asarray(merged["ade_errors"], dtype=np.float32),
        "sample_weights": np.asarray(merged["sample_weights"], dtype=np.float32),
        "scenario_id": np.asarray(merged["scenario_id"]),
        "vehicle_id": np.asarray(merged["vehicle_id"], dtype=np.int64),
        "is_interaction": np.asarray(merged["is_interaction"], dtype=bool),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_idx = np.arange(n_total)
    _save_npz(args.out_dir / "all.npz", data, all_idx)

    # Prefer strict map-prefix split when enough distinct maps exist
    rng = np.random.default_rng(args.seed)
    prefixes = np.array([map_prefix(str(s)) for s in data["scenario_id"]])
    uniq_prefixes = sorted(set(prefixes))

    if len(uniq_prefixes) >= 5:
        n_val = max(1, int(round(len(uniq_prefixes) * args.val_ratio)))
        perm = rng.permutation(uniq_prefixes)
        val_set = set(perm[:n_val])
        val_mask = np.array([p in val_set for p in prefixes])
        print(f"Using strict map-prefix split: val prefixes = {sorted(val_set)}")
    else:
        # Small-data smoke-split by (scenario_id, vehicle_id) to avoid frame leakage
        keys = np.array([f"{s}::{v}" for s, v in zip(data["scenario_id"], data["vehicle_id"])])
        uniq_keys = sorted(set(keys))
        n_val = max(1, int(round(len(uniq_keys) * args.val_ratio)))
        perm = rng.permutation(uniq_keys)
        val_set = set(perm[:n_val])
        val_mask = np.array([k in val_set for k in keys])
        print(
            f"[warn] Only {len(uniq_prefixes)} distinct map prefixes ({uniq_prefixes}). "
            f"Using vehicle-level split for smoke testing ({n_val}/{len(uniq_keys)} vehicles in val). "
            "Add more diverse _T-1 scenarios for strict map-level generalization."
        )

    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    if len(train_idx) == 0 or len(val_idx) == 0:
        perm_i = rng.permutation(n_total)
        cut = max(1, int(n_total * (1.0 - args.val_ratio)))
        train_idx, val_idx = perm_i[:cut], perm_i[cut:]

    _save_npz(args.out_dir / "train.npz", data, train_idx)
    _save_npz(args.out_dir / "val.npz", data, val_idx)


if __name__ == "__main__":
    main()
