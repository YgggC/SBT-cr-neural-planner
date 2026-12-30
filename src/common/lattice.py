"""Shared Frenet polynomial lattice generator and 24-dim feature extractor.

Single source of truth used by:
- src/data/extract_human.py   (pseudo-ego offline feature/label generation)
- src/planners/lattice_rule.py (ablation rule planner)
- src/planners/neural_lattice.py (learned scorer planner)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .frenet import SmoothFrenet, wrap_angle
from .map_utils import MapContext
from .safety_shield import ObstacleBox


FEATURE_NAMES: List[str] = [
    # Kinematics & comfort (7)
    "v_end",
    "v_mean",
    "v_end_minus_des",
    "max_abs_a_lon",
    "max_abs_a_lat",
    "rms_jerk",
    "abs_d_end",
    # Progress & geometry (5)
    "delta_s",
    "abs_yaw_err_end",
    "is_lane_change",
    "max_abs_kappa",
    "v_end_minus_curv_limit",
    # Interaction & safety margins (8)
    "min_dist_all",
    "min_ttc_front",
    "min_dist_front",
    "min_dist_rear_after_lc",
    "rel_v_rear_after_lc",
    "min_dist_side",
    "min_dist_lat_to_lead",
    "interaction_flag",
    # Road boundaries & topology (4)
    "min_dist_left_bound",
    "min_dist_right_bound",
    "lane_ends_soon_dist",
    "d_end_signed_rel",
]
NUM_FEATURES = len(FEATURE_NAMES)
assert NUM_FEATURES == 24


def _quintic_lateral(
    d0: float, d0_d: float, d0_dd: float, d1: float, T: float, t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve quintic polynomial from (d0, d0_d, d0_dd) to (d1, 0, 0) over [0, T]."""
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T
    a0 = d0
    a1 = d0_d
    a2 = 0.5 * d0_dd
    A = np.array([
        [T3, T4, T5],
        [3.0 * T2, 4.0 * T3, 5.0 * T4],
        [6.0 * T, 12.0 * T2, 20.0 * T3],
    ], dtype=np.float64)
    b = np.array([
        d1 - a0 - a1 * T - a2 * T2,
        -a1 - 2.0 * a2 * T,
        -2.0 * a2,
    ], dtype=np.float64)
    a3, a4, a5 = np.linalg.solve(A, b)
    d = a0 + a1 * t + a2 * t**2 + a3 * t**3 + a4 * t**4 + a5 * t**5
    d_d = a1 + 2.0 * a2 * t + 3.0 * a3 * t**2 + 4.0 * a4 * t**3 + 5.0 * a5 * t**4
    d_dd = 2.0 * a2 + 6.0 * a3 * t + 12.0 * a4 * t**2 + 20.0 * a5 * t**3
    return d, d_d, d_dd


def _quartic_longitudinal(
    s0: float, s0_d: float, s0_dd: float, v1: float, T: float, t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve quartic velocity-keeping polynomial from (s0, s0_d, s0_dd) to (v1, 0) over [0, T]."""
    T2 = T * T
    T3 = T2 * T
    a0 = s0
    a1 = s0_d
    a2 = 0.5 * s0_dd
    A = np.array([
        [3.0 * T2, 4.0 * T3],
        [6.0 * T, 12.0 * T2],
    ], dtype=np.float64)
    b = np.array([
        v1 - a1 - 2.0 * a2 * T,
        -2.0 * a2,
    ], dtype=np.float64)
    a3, a4 = np.linalg.solve(A, b)
    s = a0 + a1 * t + a2 * t**2 + a3 * t**3 + a4 * t**4
    s_d = a1 + 2.0 * a2 * t + 3.0 * a3 * t**2 + 4.0 * a4 * t**3
    s_dd = 2.0 * a2 + 6.0 * a3 * t + 12.0 * a4 * t**2
    # Prevent reverse travel artefacts on braking polynomials
    s_d = np.maximum(0.0, s_d)
    # Re-integrate s monotonically if clamped to 0
    if np.any(s_d == 0.0):
        s = np.empty_like(t)
        s[0] = s0
        if len(t) > 1:
            dt = np.diff(t)
            s[1:] = s0 + np.cumsum(0.5 * (s_d[:-1] + s_d[1:]) * dt)
            s_dd = np.gradient(s_d, t)
    return s, s_d, s_dd


@dataclass
class LatticeRolloutBatch:
    """Batch of K candidate trajectories, each of length H+1 (index 0 = current state)."""
    s: np.ndarray        # (K, H+1)
    s_d: np.ndarray      # (K, H+1)
    s_dd: np.ndarray     # (K, H+1)
    d: np.ndarray        # (K, H+1)
    d_d: np.ndarray      # (K, H+1)
    d_dd: np.ndarray     # (K, H+1)
    x: np.ndarray        # (K, H+1)
    y: np.ndarray        # (K, H+1)
    yaw: np.ndarray      # (K, H+1)
    v: np.ndarray        # (K, H+1)
    a_lon: np.ndarray    # (K, H+1)
    a_lat: np.ndarray    # (K, H+1)
    jerk: np.ndarray     # (K, H+1)
    kappa: np.ndarray    # (K, H+1)
    d_targets: np.ndarray  # (K,)
    v_targets: np.ndarray  # (K,)


class FrenetLatticeGenerator:
    """
    Adaptive Frenet polynomial lattice generator for general CommonRoad scenarios
    (highways, merges, curves, urban streets, and unsignalized intersections).
    """

    def __init__(
        self,
        dt: float = 0.1,
        horizon_steps: int = 20,
        max_lat_accel: float = 4.0,
        max_speed: float = 36.0,
        ego_width: float = 1.8,
        ego_length: float = 4.5,
        max_candidates: int = 60,
    ):
        self.dt = float(dt)
        self.horizon_steps = int(horizon_steps)
        self.T = self.horizon_steps * self.dt
        self.t = np.arange(self.horizon_steps + 1, dtype=np.float64) * self.dt
        self.max_lat_accel = float(max_lat_accel)
        self.max_speed = float(max_speed)
        self.ego_width = float(ego_width)
        self.ego_length = float(ego_length)
        self.max_candidates = int(max_candidates)

    def _build_d_targets(
        self,
        s0: float,
        d0: float,
        map_ctx: Optional[MapContext],
    ) -> List[float]:
        if map_ctx is not None:
            targets = map_ctx.legal_lane_targets(s0, d0, max_lanes=1)
        else:
            targets = [-3.5, 0.0, 3.5]

        # Always include staying near current lateral offset if moderately off-center
        if all(abs(d0 - tgt) > 0.7 for tgt in targets):
            targets.append(float(np.clip(d0, -6.0, 6.0)))

        # Add gentle in-lane offsets scaled by local lane width for obstacle avoidance
        lw = map_ctx.lane_width_at(s0) if map_ctx is not None else 3.5
        nudge = float(np.clip(0.24 * lw, 0.35, 0.9))
        targets.extend([-nudge, nudge])

        # Deduplicate within 0.55 m
        dedup: List[float] = []
        for tgt in sorted(targets):
            if not dedup or abs(tgt - dedup[-1]) > 0.55:
                dedup.append(float(tgt))
        return dedup[:7]

    def _build_v_targets(
        self,
        s0: float,
        s0_d: float,
        desired_v: float,
        frenet: SmoothFrenet,
    ) -> List[float]:
        # Curvature-aware limit over lookahead horizon
        s_look = np.linspace(s0, s0 + max(15.0, s0_d * self.T * 1.4), 8)
        v_curv = float(np.min(frenet.curvature_speed_limit(s_look, self.max_lat_accel, self.max_speed)))
        v_cap = min(max(desired_v, 0.0), v_curv, self.max_speed)
        v_cap = max(v_cap, 2.0)

        raw = [
            0.0,                          # stop / yield
            max(0.0, s0_d - 6.0),         # strong decel
            max(0.0, s0_d - 3.0),         # mild decel
            max(0.0, s0_d),               # maintain speed
            min(v_cap, s0_d + 3.0),       # mild accel
            min(v_cap, s0_d + 6.0),       # brisk accel
            v_cap,                        # desired/curvature speed limit
            0.5 * v_cap,                  # yield / cautious cruise
        ]
        # Clamp strictly to [0, max_speed] and deduplicate within 1.2 m/s
        dedup: List[float] = []
        for v in sorted(np.clip(raw, 0.0, self.max_speed)):
            if not dedup or abs(v - dedup[-1]) > 1.2:
                dedup.append(float(v))
        # Always include 0.0 for safe stopping in intersections
        if dedup[0] > 0.2:
            dedup.insert(0, 0.0)
        return dedup[:8]

    def generate(
        self,
        s0: float,
        s0_d: float,
        s0_dd: float,
        d0: float,
        d0_d: float,
        d0_dd: float,
        desired_v: float,
        frenet: SmoothFrenet,
        map_ctx: Optional[MapContext] = None,
    ) -> LatticeRolloutBatch:
        """Generate (K, H+1) Frenet + Cartesian candidate rollouts."""
        d_targets = self._build_d_targets(s0, d0, map_ctx)
        v_targets = self._build_v_targets(s0, s0_d, desired_v, frenet)

        # Clamp initial accel for numerical stability on noisy recordings
        s0_dd_c = float(np.clip(s0_dd, -5.0, 4.0))
        d0_dd_c = float(np.clip(d0_dd, -3.0, 3.0))
        d0_d_c = float(np.clip(d0_d, -4.0, 4.0))

        # Precompute lateral and longitudinal profiles
        lat_profiles = [_quintic_lateral(d0, d0_d_c, d0_dd_c, dtgt, self.T, self.t) for dtgt in d_targets]
        lon_profiles = [_quartic_longitudinal(s0, max(0.0, s0_d), s0_dd_c, vtgt, self.T, self.t) for vtgt in v_targets]

        rows_s, rows_sd, rows_sdd = [], [], []
        rows_d, rows_dd, rows_ddd = [], [], []
        out_dtgt, out_vtgt = [], []

        for d_tgt, (d_p, dd_p, ddd_p) in zip(d_targets, lat_profiles):
            for v_tgt, (s_p, sd_p, sdd_p) in zip(v_targets, lon_profiles):
                rows_s.append(s_p)
                rows_sd.append(sd_p)
                rows_sdd.append(sdd_p)
                rows_d.append(d_p)
                rows_dd.append(dd_p)
                rows_ddd.append(ddd_p)
                out_dtgt.append(d_tgt)
                out_vtgt.append(v_tgt)
                if len(rows_s) >= self.max_candidates:
                    break
            if len(rows_s) >= self.max_candidates:
                break

        s = np.asarray(rows_s, dtype=np.float64)
        s_d = np.asarray(rows_sd, dtype=np.float64)
        s_dd = np.asarray(rows_sdd, dtype=np.float64)
        d = np.asarray(rows_d, dtype=np.float64)
        d_d = np.asarray(rows_dd, dtype=np.float64)
        d_dd = np.asarray(rows_ddd, dtype=np.float64)

        x, y, ref_yaw, kappa = frenet.frenet_to_cartesian(s, d)

        # World heading and speed from trajectory finite differences (robust near v=0)
        dx = np.gradient(x, self.dt, axis=1)
        dy = np.gradient(y, self.dt, axis=1)
        v = np.hypot(dx, dy)

        raw_yaw = np.arctan2(dy, dx)
        # Keep ref_yaw when nearly stationary to prevent yaw flipping
        yaw = np.where(v > 0.35, raw_yaw, ref_yaw)
        yaw = np.unwrap(yaw, axis=1)

        yaw_rate = np.gradient(yaw, self.dt, axis=1)
        a_lon = np.gradient(v, self.dt, axis=1)
        a_lat = v * yaw_rate
        jerk = np.gradient(a_lon, self.dt, axis=1)

        # Suppress step-0 finite-difference boundary artefacts
        if yaw.shape[1] > 2:
            a_lat[:, 0] = a_lat[:, 1]
            a_lon[:, 0] = a_lon[:, 1]
            jerk[:, 0] = jerk[:, 1]
            jerk[:, -1] = jerk[:, -2]

        return LatticeRolloutBatch(
            s=s, s_d=s_d, s_dd=s_dd,
            d=d, d_d=d_d, d_dd=d_dd,
            x=x, y=y, yaw=yaw, v=v,
            a_lon=a_lon, a_lat=a_lat, jerk=jerk, kappa=kappa,
            d_targets=np.asarray(out_dtgt, dtype=np.float64),
            v_targets=np.asarray(out_vtgt, dtype=np.float64),
        )

    def extract_features(
        self,
        batch: LatticeRolloutBatch,
        desired_v: float,
        frenet: SmoothFrenet,
        map_ctx: Optional[MapContext],
        obstacle_boxes_per_step: List[List[ObstacleBox]],
        s_hint: Optional[float] = None,
    ) -> np.ndarray:
        """
        Extract ego/Frenet-relative 24-dim feature matrix of shape (K, 24).
        All distances are clipped to sane ranges for stable neural training.
        """
        k_num, h1 = batch.x.shape
        feats = np.zeros((k_num, NUM_FEATURES), dtype=np.float32)

        s0 = batch.s[:, 0]
        d0 = batch.d[:, 0]
        s_end = batch.s[:, -1]
        d_end = batch.d[:, -1]
        v_end = batch.v[:, -1]
        v_mean = np.mean(batch.v[:, 1:], axis=1)

        # Reference yaw and curvature along rollout
        _, ref_yaw, kappa, _ = frenet.interpolate(batch.s)
        yaw_err_end = np.abs(wrap_angle(batch.yaw[:, -1] - ref_yaw[:, -1]))
        max_abs_kappa = np.max(np.abs(kappa), axis=1)
        v_curv_lim = np.min(
            frenet.curvature_speed_limit(batch.s, self.max_lat_accel, self.max_speed),
            axis=1,
        )

        # Group 1: Kinematics & comfort (0..6)
        feats[:, 0] = v_end
        feats[:, 1] = v_mean
        feats[:, 2] = v_end - desired_v
        feats[:, 3] = np.clip(np.max(np.abs(batch.a_lon[:, 1:]), axis=1), 0.0, 15.0)
        feats[:, 4] = np.clip(np.max(np.abs(batch.a_lat[:, 1:]), axis=1), 0.0, 15.0)
        feats[:, 5] = np.clip(np.sqrt(np.mean(batch.jerk[:, 1:] ** 2, axis=1)), 0.0, 30.0)
        feats[:, 6] = np.abs(d_end)

        # Group 2: Progress & geometry (7..11)
        feats[:, 7] = np.clip(s_end - s0, -5.0, 100.0)
        feats[:, 8] = yaw_err_end
        feats[:, 9] = (np.abs(d_end - d0) > 1.5).astype(np.float32)
        feats[:, 10] = max_abs_kappa
        feats[:, 11] = v_end - v_curv_lim

        # Group 3: Interaction & safety margins (12..19)
        dist_cap = 50.0
        ttc_cap = 10.0
        min_dist_all = np.full(k_num, dist_cap, dtype=np.float64)
        min_ttc_front = np.full(k_num, ttc_cap, dtype=np.float64)
        min_dist_front = np.full(k_num, dist_cap, dtype=np.float64)
        min_dist_rear = np.full(k_num, dist_cap, dtype=np.float64)
        rel_v_rear = np.zeros(k_num, dtype=np.float64)
        min_dist_side = np.full(k_num, dist_cap, dtype=np.float64)
        min_dist_lat_lead = np.full(k_num, 10.0, dtype=np.float64)
        interaction_flag = np.zeros(k_num, dtype=np.float64)

        # Track obstacle speeds for rear/front closing velocity (prefer exact state speed)
        obs_prev_pos: Dict[int, Tuple[float, float]] = {}
        n_steps = min(h1, len(obstacle_boxes_per_step))
        hl_ego = 0.5 * self.ego_length
        hw_ego = 0.5 * self.ego_width
        disk_offsets = np.array([-max(0.0, hl_ego - hw_ego), 0.0, max(0.0, hl_ego - hw_ego)], dtype=np.float64)

        for t in range(n_steps):
            boxes = obstacle_boxes_per_step[t]
            if not boxes:
                continue
            ox = np.array([b.cx for b in boxes], dtype=np.float64)
            oy = np.array([b.cy for b in boxes], dtype=np.float64)
            oyaw = np.array([b.yaw for b in boxes], dtype=np.float64)
            ohl = np.array([b.half_len for b in boxes], dtype=np.float64)
            ohw = np.array([b.half_wid for b in boxes], dtype=np.float64)
            oxy = np.stack([ox, oy], axis=1)
            os_arr, od_arr = frenet.cartesian_to_frenet(oxy, s_hint=float(s_hint if s_hint is not None else s0[0]), window=100.0)

            ov = np.zeros(len(boxes), dtype=np.float64)
            for j, b in enumerate(boxes):
                if not b.is_dynamic:
                    ov[j] = 0.0
                elif b.v > 1e-4:
                    ov[j] = float(b.v)
                elif b.obstacle_id in obs_prev_pos:
                    px, py = obs_prev_pos[b.obstacle_id]
                    ov[j] = np.hypot(b.cx - px, b.cy - py) / self.dt
                obs_prev_pos[b.obstacle_id] = (b.cx, b.cy)

            ex = batch.x[:, t]
            ey = batch.y[:, t]
            eyaw = batch.yaw[:, t]
            es = batch.s[:, t][:, None]
            ed = batch.d[:, t][:, None]
            ev = batch.v[:, t][:, None]

            # Accurate surface clearance: 3-disk ego approximation in each obstacle's local box frame
            ce = np.cos(eyaw)[:, None]
            se = np.sin(eyaw)[:, None]
            dx_disks = ex[:, None] + ce * disk_offsets[None, :]  # (K, 3)
            dy_disks = ey[:, None] + se * disk_offsets[None, :]  # (K, 3)
            rel_x = dx_disks[:, :, None] - ox[None, None, :]     # (K, 3, O)
            rel_y = dy_disks[:, :, None] - oy[None, None, :]     # (K, 3, O)
            co = np.cos(oyaw)[None, None, :]
            so = np.sin(oyaw)[None, None, :]
            u_loc = np.abs(rel_x * co + rel_y * so)
            v_loc = np.abs(-rel_x * so + rel_y * co)
            du = np.maximum(0.0, u_loc - ohl[None, None, :])
            dv = np.maximum(0.0, v_loc - ohw[None, None, :])
            disk_clr = np.maximum(0.0, np.hypot(du, dv) - hw_ego)  # (K, 3, O)
            euclid = np.min(disk_clr, axis=1)  # (K, O)
            min_dist_all = np.minimum(min_dist_all, np.min(euclid, axis=1))

            ds = os_arr[None, :] - es
            dd = np.abs(od_arr[None, :] - ed)
            same_lane = dd < 2.2
            adj_lane = (dd >= 2.2) & (dd < 5.0)

            # Front vehicle in same lane
            front_mask = same_lane & (ds > 0.0) & (ds < dist_cap)
            if np.any(front_mask):
                gap_f = np.where(front_mask, np.maximum(0.0, ds - hl_ego - ohl[None, :]), dist_cap)
                f_min = np.min(gap_f, axis=1)
                min_dist_front = np.minimum(min_dist_front, f_min)
                f_lat = np.where(front_mask, dd, 10.0)
                min_dist_lat_lead = np.minimum(min_dist_lat_lead, np.min(f_lat, axis=1))

                closing = ev - ov[None, :]
                ttc = np.where(front_mask & (closing > 0.3), gap_f / np.maximum(closing, 0.3), ttc_cap)
                min_ttc_front = np.minimum(min_ttc_front, np.min(ttc, axis=1))

            # Rear vehicle in same/target lane (relevant for cut-in / lane change)
            rear_mask = same_lane & (ds < 0.0) & (ds > -dist_cap)
            if np.any(rear_mask):
                gap_r = np.where(rear_mask, np.maximum(0.0, -ds - hl_ego - ohl[None, :]), dist_cap)
                idx_r = np.argmin(gap_r, axis=1)
                row_min_r = gap_r[np.arange(k_num), idx_r]
                update = row_min_r < min_dist_rear
                min_dist_rear = np.where(update, row_min_r, min_dist_rear)
                closing_r = ov[idx_r] - batch.v[:, t]
                rel_v_rear = np.where(update, np.clip(closing_r, -20.0, 20.0), rel_v_rear)

            # Side vehicle in adjacent lane
            side_mask = adj_lane & (np.abs(ds) < 12.0)
            if np.any(side_mask):
                side_d = np.where(side_mask, euclid, dist_cap)
                min_dist_side = np.minimum(min_dist_side, np.min(side_d, axis=1))

        interaction_flag = ((min_ttc_front < 4.5) | (min_dist_all < 8.0)).astype(np.float64)

        feats[:, 12] = np.clip(min_dist_all, 0.0, dist_cap)
        feats[:, 13] = np.clip(min_ttc_front, 0.0, ttc_cap)
        feats[:, 14] = np.clip(min_dist_front, 0.0, dist_cap)
        feats[:, 15] = np.clip(min_dist_rear, 0.0, dist_cap)
        feats[:, 16] = np.clip(rel_v_rear, -20.0, 20.0)
        feats[:, 17] = np.clip(min_dist_side, 0.0, dist_cap)
        feats[:, 18] = np.clip(min_dist_lat_lead, 0.0, 10.0)
        feats[:, 19] = interaction_flag

        # Group 4: Road boundaries & topology (20..23)
        if map_ctx is not None:
            d_right, d_left = map_ctx.corridor_bounds(batch.s)
            hw = 0.5 * self.ego_width
            dist_left = np.min(d_left - hw - batch.d, axis=1)
            dist_right = np.min(batch.d - (d_right + hw), axis=1)
            lane_end = np.array(
                [map_ctx.lane_end_distance(float(s_end[i]), float(d_end[i]), lookahead=80.0) for i in range(k_num)],
                dtype=np.float64,
            )
        else:
            dist_left = np.full(k_num, 5.0)
            dist_right = np.full(k_num, 5.0)
            lane_end = np.full(k_num, 80.0)

        feats[:, 20] = np.clip(dist_left, -2.0, 15.0)
        feats[:, 21] = np.clip(dist_right, -2.0, 15.0)
        feats[:, 22] = np.clip(lane_end, 0.0, 80.0)
        feats[:, 23] = np.clip(d_end - d0, -10.0, 10.0)

        return np.nan_to_num(feats, nan=0.0, posinf=50.0, neginf=-50.0)
