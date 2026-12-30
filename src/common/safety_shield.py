"""Hard safety filter executed before neural or rule trajectory scoring."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from commonroad.geometry.shape import Circle, Polygon, Rectangle
from commonroad.scenario.obstacle import DynamicObstacle, StaticObstacle
from .frenet import SmoothFrenet, wrap_angle
from .map_utils import MapContext


@dataclass
class ObstacleBox:
    """Oriented 2D bounding box snapshot at one discrete time step."""
    obstacle_id: int
    cx: float
    cy: float
    yaw: float
    half_len: float
    half_wid: float
    radius: float
    is_dynamic: bool
    v: float = 0.0


def _extract_box_from_shape(
    obs_id: int,
    shape: Any,
    cx: float,
    cy: float,
    yaw: float,
    is_dynamic: bool,
    v: float = 0.0,
) -> ObstacleBox:
    if isinstance(shape, Rectangle):
        hl = 0.5 * float(shape.length)
        hw = 0.5 * float(shape.width)
    elif isinstance(shape, Circle):
        hl = hw = float(shape.radius)
    elif isinstance(shape, Polygon):
        verts = np.asarray(shape.vertices, dtype=np.float64)
        c, s = np.cos(-yaw), np.sin(-yaw)
        rot = np.array([[c, -s], [s, c]])
        local = verts @ rot.T
        hl = 0.5 * float(np.max(local[:, 0]) - np.min(local[:, 0]))
        hw = 0.5 * float(np.max(local[:, 1]) - np.min(local[:, 1]))
    else:
        hl, hw = 2.2, 1.0
    radius = float(np.hypot(hl, hw))
    return ObstacleBox(obs_id, float(cx), float(cy), float(yaw), hl, hw, radius, is_dynamic, float(v))


def get_obstacle_boxes_at_step(
    obstacles: Sequence[Any],
    time_step: int,
    exclude_ids: Optional[set] = None,
) -> List[ObstacleBox]:
    """Extract oriented obstacle boxes at a discrete CommonRoad time step."""
    boxes: List[ObstacleBox] = []
    for obs in obstacles:
        if exclude_ids and obs.obstacle_id in exclude_ids:
            continue
        if isinstance(obs, StaticObstacle):
            st = obs.initial_state
            boxes.append(
                _extract_box_from_shape(
                    obs.obstacle_id,
                    obs.obstacle_shape,
                    st.position[0],
                    st.position[1],
                    getattr(st, "orientation", 0.0),
                    is_dynamic=False,
                    v=0.0,
                )
            )
        elif isinstance(obs, DynamicObstacle):
            st = obs.state_at_time(time_step)
            if st is None:
                continue
            boxes.append(
                _extract_box_from_shape(
                    obs.obstacle_id,
                    obs.obstacle_shape,
                    st.position[0],
                    st.position[1],
                    getattr(st, "orientation", 0.0),
                    is_dynamic=True,
                    v=float(getattr(st, "velocity", 0.0)),
                )
            )
    return boxes


def extrapolate_boxes_cv(
    boxes_t0: Sequence[ObstacleBox],
    horizon_steps: int,
    dt: float,
) -> List[List[ObstacleBox]]:
    """Extrapolate t0 obstacle snapshots over [0, horizon_steps] with constant velocity."""
    out: List[List[ObstacleBox]] = []
    for k in range(horizon_steps + 1):
        t_off = k * dt
        step_boxes: List[ObstacleBox] = []
        for b in boxes_t0:
            if not b.is_dynamic or abs(b.v) < 1e-4 or k == 0:
                step_boxes.append(b)
            else:
                step_boxes.append(
                    ObstacleBox(
                        obstacle_id=b.obstacle_id,
                        cx=b.cx + b.v * np.cos(b.yaw) * t_off,
                        cy=b.cy + b.v * np.sin(b.yaw) * t_off,
                        yaw=b.yaw,
                        half_len=b.half_len,
                        half_wid=b.half_wid,
                        radius=b.radius,
                        is_dynamic=True,
                        v=b.v,
                    )
                )
        out.append(step_boxes)
    return out


def _obb_overlap_batch(
    ego_x: np.ndarray,
    ego_y: np.ndarray,
    ego_yaw: np.ndarray,
    ego_hl: float,
    ego_hw: float,
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    obs_yaw: np.ndarray,
    obs_hl: np.ndarray,
    obs_hw: np.ndarray,
) -> np.ndarray:
    """
    Exact 2D SAT oriented bounding box overlap check.
    Broadcasts ego shape (M,) against obs shape (O,) -> boolean (M, O).
    """
    dx = ego_x[:, None] - obs_x[None, :]
    dy = ego_y[:, None] - obs_y[None, :]

    # Quick circle broadphase
    ego_r = np.hypot(ego_hl, ego_hw)
    obs_r = np.hypot(obs_hl, obs_hw)
    r_sum = ego_r + obs_r[None, :]
    close = (dx * dx + dy * dy) <= (r_sum * r_sum)
    if not np.any(close):
        return close

    ce = np.cos(ego_yaw)[:, None]
    se = np.sin(ego_yaw)[:, None]
    co = np.cos(obs_yaw)[None, :]
    so = np.sin(obs_yaw)[None, :]

    # Axes: ego_u=(ce, se), ego_v=(-se, ce), obs_u=(co, so), obs_v=(-so, co)
    c_rel = np.abs(ce * co + se * so)
    s_rel = np.abs(-se * co + ce * so)

    # 1. Ego U axis
    t1 = np.abs(dx * ce + dy * se)
    sep1 = t1 > (ego_hl + obs_hl[None, :] * c_rel + obs_hw[None, :] * s_rel)
    # 2. Ego V axis
    t2 = np.abs(-dx * se + dy * ce)
    sep2 = t2 > (ego_hw + obs_hl[None, :] * s_rel + obs_hw[None, :] * c_rel)
    # 3. Obs U axis
    t3 = np.abs(dx * co + dy * so)
    sep3 = t3 > (obs_hl[None, :] + ego_hl * c_rel + ego_hw * s_rel)
    # 4. Obs V axis
    t4 = np.abs(-dx * so + dy * co)
    sep4 = t4 > (obs_hw[None, :] + ego_hl * s_rel + ego_hw * c_rel)

    return close & ~(sep1 | sep2 | sep3 | sep4)


class SafetyShield:
    """
    Hard feasibility filter executed before rule or neural trajectory scoring.

    Rejects candidate trajectories that:
    1. Collide with any static or dynamic obstacle (oriented box + safety margin)
    2. Leave the legal same-direction drivable corridor (off-road / oncoming lane)
    3. Point opposite to the reference path (|yaw - ref_yaw| > max_yaw_err)
    4. Exceed physical acceleration bounds (|a_lat| > hard_lat_accel or |a_lon| > hard_lon_accel)
    """

    def __init__(
        self,
        ego_length: float = 4.5,
        ego_width: float = 1.8,
        margin_lon: float = 0.25,
        margin_lat: float = 0.15,
        hard_lat_accel: float = 8.0,
        hard_lon_accel: float = 9.0,
        road_margin: float = 0.35,
        max_yaw_err_rad: float = np.deg2rad(85.0),
    ):
        self.ego_length = float(ego_length)
        self.ego_width = float(ego_width)
        self.ego_hl = 0.5 * self.ego_length + margin_lon
        self.ego_hw = 0.5 * self.ego_width + margin_lat
        self.hard_lat_accel = float(hard_lat_accel)
        self.hard_lon_accel = float(hard_lon_accel)
        self.road_margin = float(road_margin)
        self.max_yaw_err_rad = float(max_yaw_err_rad)

    def check_candidates(
        self,
        x: np.ndarray,
        y: np.ndarray,
        yaw: np.ndarray,
        d: np.ndarray,
        s: np.ndarray,
        a_lon: np.ndarray,
        a_lat: np.ndarray,
        frenet: SmoothFrenet,
        map_ctx: Optional[MapContext],
        obstacle_boxes_per_step: List[List[ObstacleBox]],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Evaluate feasibility of K candidate trajectories of length H.
        Arrays have shape (K, H). `obstacle_boxes_per_step` has length H.

        Returns:
            feasible_mask: bool (K,)
            reasons: dict of bool masks (K,) for diagnostics
        """
        k_num, h_num = x.shape
        coll = np.zeros(k_num, dtype=bool)
        offroad = np.zeros(k_num, dtype=bool)
        wrong_way = np.zeros(k_num, dtype=bool)
        dyn_fail = np.zeros(k_num, dtype=bool)

        # 1. Acceleration limits
        if a_lat.size > 0:
            dyn_fail |= np.max(np.abs(a_lat), axis=1) > self.hard_lat_accel
        if a_lon.size > 0:
            dyn_fail |= np.max(np.abs(a_lon), axis=1) > self.hard_lon_accel

        # 2. Wrong-way check against reference path heading
        _, ref_yaw, _, _ = frenet.interpolate(s)
        yaw_err = np.abs(wrap_angle(yaw - ref_yaw))
        wrong_way |= np.max(yaw_err, axis=1) > self.max_yaw_err_rad

        # 3. Road boundary / oncoming-lane check
        if map_ctx is not None:
            d_right, d_left = map_ctx.corridor_bounds(s)
            hw_eff = max(0.0, 0.5 * self.ego_width - self.road_margin)
            out_left = d > (d_left - hw_eff)
            out_right = d < (d_right + hw_eff)
            offroad |= np.any(out_left | out_right, axis=1)

        # 4. Oriented-box collision check per time step
        n_steps = min(h_num, len(obstacle_boxes_per_step))
        for t in range(n_steps):
            boxes = obstacle_boxes_per_step[t]
            if not boxes:
                continue
            ox = np.array([b.cx for b in boxes], dtype=np.float64)
            oy = np.array([b.cy for b in boxes], dtype=np.float64)
            oyaw = np.array([b.yaw for b in boxes], dtype=np.float64)
            ohl = np.array([b.half_len for b in boxes], dtype=np.float64)
            ohw = np.array([b.half_wid for b in boxes], dtype=np.float64)

            hits = _obb_overlap_batch(
                x[:, t], y[:, t], yaw[:, t], self.ego_hl, self.ego_hw,
                ox, oy, oyaw, ohl, ohw,
            )
            coll |= np.any(hits, axis=1)

        feasible = ~(coll | offroad | wrong_way | dyn_fail)
        return feasible, {
            "collision": coll,
            "offroad": offroad,
            "wrong_way": wrong_way,
            "dyn_fail": dyn_fail,
        }

    def check_single_trajectory_collision(
        self,
        x: np.ndarray,
        y: np.ndarray,
        yaw: np.ndarray,
        obstacle_boxes_per_step: List[List[ObstacleBox]],
        margin_lon: float = 0.0,
        margin_lat: float = 0.0,
    ) -> bool:
        """Return True if a single trajectory collides with any obstacle."""
        hl = 0.5 * self.ego_length + margin_lon
        hw = 0.5 * self.ego_width + margin_lat
        n_steps = min(len(x), len(obstacle_boxes_per_step))
        for t in range(n_steps):
            boxes = obstacle_boxes_per_step[t]
            if not boxes:
                continue
            ox = np.array([b.cx for b in boxes], dtype=np.float64)
            oy = np.array([b.cy for b in boxes], dtype=np.float64)
            oyaw = np.array([b.yaw for b in boxes], dtype=np.float64)
            ohl = np.array([b.half_len for b in boxes], dtype=np.float64)
            ohw = np.array([b.half_wid for b in boxes], dtype=np.float64)
            hits = _obb_overlap_batch(
                np.array([x[t]]), np.array([y[t]]), np.array([yaw[t]]),
                hl, hw, ox, oy, oyaw, ohl, ohw,
            )
            if np.any(hits):
                return True
        return False

    def select_least_unsafe_candidate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        yaw: np.ndarray,
        v: np.ndarray,
        reasons: Dict[str, np.ndarray],
        obstacle_boxes_per_step: List[List[ObstacleBox]],
    ) -> Optional[int]:
        """
        When no candidate is strictly feasible, pick the candidate that avoids
        wrong-way/offroad if possible and maximizes time-to-first-collision
        while preferring lower terminal speed.
        """
        k_num, h_num = x.shape
        if k_num == 0:
            return None

        first_hit = np.full(k_num, h_num + 1, dtype=np.int64)
        n_steps = min(h_num, len(obstacle_boxes_per_step))
        for t in range(n_steps):
            boxes = obstacle_boxes_per_step[t]
            if not boxes:
                continue
            ox = np.array([b.cx for b in boxes], dtype=np.float64)
            oy = np.array([b.cy for b in boxes], dtype=np.float64)
            oyaw = np.array([b.yaw for b in boxes], dtype=np.float64)
            ohl = np.array([b.half_len for b in boxes], dtype=np.float64)
            ohw = np.array([b.half_wid for b in boxes], dtype=np.float64)
            hits = _obb_overlap_batch(
                x[:, t], y[:, t], yaw[:, t], 0.5 * self.ego_length, 0.5 * self.ego_width,
                ox, oy, oyaw, ohl, ohw,
            )
            coll_t = np.any(hits, axis=1)
            first_hit = np.where(coll_t & (first_hit > h_num), t, first_hit)

        wrong_way = reasons.get("wrong_way", np.zeros(k_num, dtype=bool))
        offroad = reasons.get("offroad", np.zeros(k_num, dtype=bool))
        # Prefer: on-road & right-way > late collision > lower terminal speed
        score = (
            first_hit.astype(np.float64) * 100.0
            - wrong_way.astype(np.float64) * 1000.0
            - offroad.astype(np.float64) * 300.0
            - v[:, -1] * 2.0
        )
        return int(np.argmax(score))


def generate_emergency_stop(
    s0: float,
    s0_d: float,
    d0: float,
    frenet: SmoothFrenet,
    dt: float = 0.1,
    horizon_steps: int = 20,
    decel: float = -6.0,
) -> Dict[str, np.ndarray]:
    """Smooth in-lane emergency braking fallback trajectory of length horizon_steps + 1."""
    t = np.arange(horizon_steps + 1, dtype=np.float64) * dt
    v = np.maximum(0.0, s0_d + decel * t)
    if s0_d > 1e-3:
        t_stop = min(float(t[-1]), -s0_d / decel)
    else:
        t_stop = 0.0
    t_eff = np.minimum(t, t_stop)
    s = s0 + s0_d * t_eff + 0.5 * decel * t_eff * t_eff
    a_lon = np.where(t < t_stop, decel, 0.0)
    # Gently hold lateral offset (no sudden swerve during emergency braking)
    d = np.full_like(t, d0)
    x, y, ref_yaw, kappa = frenet.frenet_to_cartesian(s, d)
    a_lat = v * v * kappa
    return {
        "s": s,
        "s_d": v,
        "s_dd": a_lon,
        "d": d,
        "d_d": np.zeros_like(t),
        "d_dd": np.zeros_like(t),
        "x": x,
        "y": y,
        "yaw": ref_yaw,
        "v": v,
        "a_lon": a_lon,
        "a_lat": a_lat,
        "jerk": np.zeros_like(t),
        "kappa": kappa,
    }
