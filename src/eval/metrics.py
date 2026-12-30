"""Closed-loop motion-planning evaluation metrics shared by all planners."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from src.common.frenet import SmoothFrenet
from src.common.map_utils import MapContext
from src.common.safety_shield import SafetyShield, get_obstacle_boxes_at_step


@dataclass
class EpisodeMetrics:
    scenario_id: str
    planner: str
    success: bool
    safe_complete: bool
    goal_reached: bool
    collision: bool
    off_road: bool
    plan_failed: bool
    steps: int
    fallback_count: int
    avg_speed_mps: float
    max_abs_a_lat: float
    rms_jerk: float
    min_clearance_m: float
    runtime_mean_ms: float
    runtime_p95_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_episode(
    scenario: Any,
    scenario_id: str,
    planner_name: str,
    states: List[Any],
    goal_reached: bool,
    plan_failed: bool,
    fallback_count: int,
    step_times_ms: List[float],
    frenet: SmoothFrenet,
    map_ctx: Optional[MapContext],
    ego_length: float = 4.5,
    ego_width: float = 1.8,
) -> EpisodeMetrics:
    """Compute standardized closed-loop safety, comfort, efficiency, and runtime metrics."""
    dt = float(scenario.dt)
    n = len(states)
    if n == 0:
        return EpisodeMetrics(
            scenario_id=scenario_id,
            planner=planner_name,
            success=False,
            safe_complete=False,
            goal_reached=False,
            collision=False,
            off_road=False,
            plan_failed=True,
            steps=0,
            fallback_count=fallback_count,
            avg_speed_mps=0.0,
            max_abs_a_lat=0.0,
            rms_jerk=0.0,
            min_clearance_m=0.0,
            runtime_mean_ms=0.0,
            runtime_p95_ms=0.0,
        )

    xs = np.array([float(s.position[0]) for s in states], dtype=np.float64)
    ys = np.array([float(s.position[1]) for s in states], dtype=np.float64)
    yaws = np.unwrap(np.array([float(getattr(s, "orientation", 0.0)) for s in states], dtype=np.float64))
    vs = np.array([float(getattr(s, "velocity", 0.0)) for s in states], dtype=np.float64)
    ts = np.array([int(s.time_step) for s in states], dtype=np.int64)

    shield = SafetyShield(ego_length=ego_length, ego_width=ego_width)
    obs_per_step = [get_obstacle_boxes_at_step(scenario.obstacles, int(t)) for t in ts]
    collision = shield.check_single_trajectory_collision(xs, ys, yaws, obs_per_step, margin_lon=0.0, margin_lat=0.0)

    # Approximate minimum surface clearance to any obstacle
    min_clr = 50.0
    ego_r = 0.5 * ego_width
    for k in range(n):
        for b in obs_per_step[k]:
            dist_c = float(np.hypot(xs[k] - b.cx, ys[k] - b.cy))
            clr = max(0.0, dist_c - ego_r - min(b.half_len, b.half_wid))
            if clr < min_clr:
                min_clr = clr

    # Off-road check against legal corridor bounds (allow generous 0.6m margin to avoid XML edge jitter)
    off_road = False
    if map_ctx is not None:
        s_arr, d_arr = frenet.cartesian_to_frenet(np.stack([xs, ys], axis=1))
        d_right, d_left = map_ctx.corridor_bounds(s_arr)
        hw = max(0.0, 0.5 * ego_width - 0.6)
        if np.any(d_arr > d_left - hw + 0.5) or np.any(d_arr < d_right + hw - 0.5):
            off_road = True

    # Comfort metrics from executed trajectory
    if n >= 3:
        yaw_rate = np.gradient(yaws, dt)
        a_lat = vs * yaw_rate
        a_lon = np.gradient(vs, dt)
        jerk = np.gradient(a_lon, dt)
        max_abs_a_lat = float(np.max(np.abs(a_lat)))
        rms_jerk = float(np.sqrt(np.mean(jerk ** 2)))
    else:
        max_abs_a_lat = 0.0
        rms_jerk = 0.0

    avg_speed = float(np.mean(vs))
    rt_mean = float(np.mean(step_times_ms)) if step_times_ms else 0.0
    rt_p95 = float(np.percentile(step_times_ms, 95)) if step_times_ms else 0.0

    # Success: reached goal without collision/off-road/failure; safe_complete: survived episode safely
    safe_complete = bool(not collision and not off_road and not plan_failed)
    success = bool(goal_reached and safe_complete)

    return EpisodeMetrics(
        scenario_id=scenario_id,
        planner=planner_name,
        success=success,
        safe_complete=safe_complete,
        goal_reached=bool(goal_reached),
        collision=bool(collision),
        off_road=bool(off_road),
        plan_failed=bool(plan_failed),
        steps=int(n),
        fallback_count=int(fallback_count),
        avg_speed_mps=avg_speed,
        max_abs_a_lat=max_abs_a_lat,
        rms_jerk=rms_jerk,
        min_clearance_m=float(min_clr),
        runtime_mean_ms=rt_mean,
        runtime_p95_ms=rt_p95,
    )
