"""Ablation planner: physics-safe Frenet lattice + hand-crafted cost weights.

Shares the exact closed-loop adapter interface as `ReactivePlannerAdapter` and
serves as the shared base class for `NeuralLatticePlanner` so the only difference
between rule and neural planners is the scoring function over safe candidates.
"""

from typing import Any, List, Optional, Tuple
import numpy as np

from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.state import CustomState
from commonroad.scenario.trajectory import Trajectory

from src.common.frenet import SmoothFrenet
from src.common.lattice import FrenetLatticeGenerator, LatticeRolloutBatch
from src.common.map_utils import MapContext
from src.common.safety_shield import (
    SafetyShield,
    extrapolate_boxes_cv,
    generate_emergency_stop,
    get_obstacle_boxes_at_step,
)


def _compute_rule_scores(features: np.ndarray, feasible_mask: np.ndarray) -> np.ndarray:
    """
    Hand-crafted linear utility (higher = better) over the 24-dim feature matrix.
    Feature indices match src/common/lattice.py::FEATURE_NAMES.
    """
    # Positive weights = reward, negative weights = cost
    v_end_minus_des = features[:, 2]
    max_a_lon = features[:, 3]
    max_a_lat = features[:, 4]
    rms_jerk = features[:, 5]
    abs_d_end = features[:, 6]
    delta_s = features[:, 7]
    yaw_err = features[:, 8]
    is_lc = features[:, 9]
    v_over_curv = np.maximum(0.0, features[:, 11])
    min_dist_all = features[:, 12]
    min_ttc = features[:, 13]
    min_dist_front = features[:, 14]
    min_dist_rear = features[:, 15]
    rel_v_rear = np.maximum(0.0, features[:, 16])
    dist_left = features[:, 20]
    dist_right = features[:, 21]
    lane_end = features[:, 22]

    # Soft clearance / TTC penalties
    ttc_pen = np.where(min_ttc < 3.5, (3.5 - min_ttc) ** 2, 0.0)
    close_pen = np.where(min_dist_all < 4.0, (4.0 - min_dist_all) ** 2, 0.0)
    front_pen = np.where(min_dist_front < 10.0, (10.0 - min_dist_front) * 0.4, 0.0)
    rear_cut_pen = is_lc * np.where(min_dist_rear < 8.0, (8.0 - min_dist_rear) * (0.4 + 0.08 * rel_v_rear), 0.0)
    bound_pen = np.where(np.minimum(dist_left, dist_right) < 0.8, 1.5, 0.0)
    lane_end_pen = np.where(lane_end < 25.0, (25.0 - lane_end) * 0.08, 0.0)

    scores = (
        0.35 * delta_s
        - 0.30 * np.abs(v_end_minus_des)
        - 0.35 * max_a_lon
        - 0.55 * max_a_lat
        - 0.12 * rms_jerk
        - 0.55 * abs_d_end
        - 1.20 * yaw_err
        - 0.80 * is_lc
        - 1.50 * v_over_curv
        - 1.60 * ttc_pen
        - 1.20 * close_pen
        - front_pen
        - rear_cut_pen
        - bound_pen
        - lane_end_pen
    )
    scores = scores.astype(np.float64)
    scores[~feasible_mask] = -np.inf
    return scores


class RuleLatticePlanner:
    """
    Standalone closed-loop Frenet lattice planner using hand-crafted rule costs.
    Uses the exact same SafetyShield, lattice generator, and feature extractor
    as `NeuralLatticePlanner`.
    """

    name: str = "rule_lattice"

    def __init__(
        self,
        dt: float = 0.1,
        horizon_steps: int = 20,
        replanning_frequency: int = 3,
        max_lat_accel: float = 4.0,
        hard_lat_accel: float = 8.0,
        max_candidates: int = 60,
        prediction_mode: str = "oracle",
        **kwargs: Any,
    ):
        self.dt = float(dt)
        self.horizon_steps = int(horizon_steps)
        self.replanning_frequency = int(replanning_frequency)
        self.max_lat_accel = float(max_lat_accel)
        self.hard_lat_accel = float(hard_lat_accel)
        self.max_candidates = int(max_candidates)
        if prediction_mode not in ("oracle", "cv"):
            raise ValueError(f"prediction_mode must be 'oracle' or 'cv', got {prediction_mode}")
        self.prediction_mode = prediction_mode
        self.params = kwargs

        self.scenario = None
        self.planning_problem = None
        self.config = None
        self.frenet: Optional[SmoothFrenet] = None
        self.map_ctx: Optional[MapContext] = None
        self.generator: Optional[FrenetLatticeGenerator] = None
        self.shield: Optional[SafetyShield] = None

        self.ego_length: float = 4.5
        self.ego_width: float = 1.8
        self.desired_v: float = 15.0
        self.decisions: List[str] = []
        self.fallback_count: int = 0
        self.replan_count: int = 0

        self._recorded_states: List[CustomState] = []
        self._t0: int = 0
        self._curr_s_hint: float = 0.0
        self._active_traj: Optional[dict] = None
        self._active_start_step: int = 0
        self._last_batch: Optional[LatticeRolloutBatch] = None
        self._last_feasible: Optional[np.ndarray] = None
        self._last_chosen_idx: int = -1
        self._last_plan_states: List[CustomState] = []

    def reset(
        self,
        scenario: Any,
        planning_problem: Any,
        reference_path: np.ndarray,
        config: Any,
    ) -> None:
        self.scenario = scenario
        self.planning_problem = planning_problem
        self.config = config
        self.dt = float(config.planning.dt)
        self.replanning_frequency = max(1, int(config.planning.replanning_frequency))
        self.ego_length = float(config.vehicle.length)
        self.ego_width = float(config.vehicle.width)
        self.decisions = []
        self.fallback_count = 0
        self.replan_count = 0

        self.frenet = SmoothFrenet(reference_path, resample_ds=1.5, smooth_window=9)
        self.map_ctx = MapContext(scenario.lanelet_network, self.frenet)
        cfg_vmax = float(getattr(config.sampling, "v_max", 36.0))
        eff_vmax = cfg_vmax if cfg_vmax > 1.0 else 36.0
        self.generator = FrenetLatticeGenerator(
            dt=self.dt,
            horizon_steps=self.horizon_steps,
            max_lat_accel=self.max_lat_accel,
            max_speed=eff_vmax,
            ego_width=self.ego_width,
            ego_length=self.ego_length,
            max_candidates=self.max_candidates,
        )
        self.shield = SafetyShield(
            ego_length=self.ego_length,
            ego_width=self.ego_width,
            hard_lat_accel=self.hard_lat_accel,
        )

        x0 = planning_problem.initial_state
        v0 = float(getattr(x0, "velocity", 0.0))
        self.desired_v = self._infer_desired_velocity(v0)

        init_state = CustomState(
            time_step=int(x0.time_step),
            position=np.asarray(x0.position, dtype=np.float64).copy(),
            velocity=v0,
            orientation=float(getattr(x0, "orientation", 0.0)),
            acceleration=float(getattr(x0, "acceleration", 0.0)),
        )
        self._recorded_states = [init_state]
        self._t0 = int(x0.time_step)
        s0, _ = self.frenet.cartesian_to_frenet(init_state.position)
        self._curr_s_hint = float(s0)
        self._active_traj = None
        self._active_start_step = int(x0.time_step)
        self._last_batch = None
        self._last_feasible = None
        self._last_chosen_idx = -1
        self._last_plan_states = [init_state]

    def _infer_desired_velocity(self, v0: float) -> float:
        # Use target goal velocity if specified, else preserve comfortable cruise speed
        goal = getattr(self.planning_problem, "goal", None)
        if goal is not None:
            for gs in goal.state_list:
                vel = getattr(gs, "velocity", None)
                if vel is not None:
                    return float(np.clip(0.5 * (vel.start + vel.end), 2.0, 36.0))
        return float(np.clip(max(v0, 10.0), 6.0, 33.3))

    def score_candidates(
        self,
        features: np.ndarray,
        feasible_mask: np.ndarray,
        batch: LatticeRolloutBatch,
    ) -> np.ndarray:
        """Return scalar score per candidate (higher = better). Override in subclasses."""
        return _compute_rule_scores(features, feasible_mask)

    def _plan_from_state(self, state: CustomState) -> bool:
        t0 = int(state.time_step)
        s0, s0_d, s0_dd, d0, d0_d, d0_dd = self.frenet.world_state_to_frenet(
            float(state.position[0]),
            float(state.position[1]),
            float(state.orientation),
            float(state.velocity),
            float(getattr(state, "acceleration", 0.0)),
            s_hint=self._curr_s_hint,
        )
        self._curr_s_hint = s0

        batch = self.generator.generate(
            s0, s0_d, s0_dd, d0, d0_d, d0_dd,
            desired_v=self.desired_v,
            frenet=self.frenet,
            map_ctx=self.map_ctx,
        )
        if self.prediction_mode == "cv":
            boxes_t0 = get_obstacle_boxes_at_step(self.scenario.obstacles, t0)
            obs_per_step = extrapolate_boxes_cv(boxes_t0, self.horizon_steps, self.dt)
        else:
            obs_per_step = [
                get_obstacle_boxes_at_step(self.scenario.obstacles, t0 + k)
                for k in range(self.horizon_steps + 1)
            ]
        feasible, reasons = self.shield.check_candidates(
            batch.x, batch.y, batch.yaw, batch.d, batch.s,
            batch.a_lon, batch.a_lat, self.frenet, self.map_ctx, obs_per_step,
        )

        self._last_batch = batch
        self._last_feasible = feasible
        self.replan_count += 1

        if np.any(feasible):
            feats = self.generator.extract_features(
                batch, self.desired_v, self.frenet, self.map_ctx, obs_per_step, s_hint=s0
            )
            scores = self.score_candidates(feats, feasible, batch)
            scores = np.where(feasible, scores, -np.inf)
            best_idx = int(np.argmax(scores))
            self._last_chosen_idx = best_idx
            self._active_traj = {
                "x": batch.x[best_idx],
                "y": batch.y[best_idx],
                "yaw": batch.yaw[best_idx],
                "v": batch.v[best_idx],
                "a_lon": batch.a_lon[best_idx],
            }
            tag = "lane_change" if abs(batch.d[best_idx, -1] - d0) > 1.5 else (
                "brake" if batch.v[best_idx, -1] < max(0.0, s0_d - 2.5) else "cruise"
            )
            self.decisions.append(tag)
        else:
            self.fallback_count += 1
            self._last_chosen_idx = -1
            fb = generate_emergency_stop(
                s0, s0_d, d0, self.frenet, dt=self.dt, horizon_steps=self.horizon_steps
            )
            fb_coll = self.shield.check_single_trajectory_collision(
                fb["x"], fb["y"], fb["yaw"], obs_per_step, margin_lon=0.0, margin_lat=0.0
            )
            fb_offroad = False
            if self.map_ctx is not None:
                dr, dl = self.map_ctx.corridor_bounds(fb["s"])
                hw_eff = max(0.0, 0.5 * self.ego_width - self.shield.road_margin)
                fb_offroad = bool(np.any((fb["d"] > dl - hw_eff) | (fb["d"] < dr + hw_eff)))

            if not fb_coll and not fb_offroad:
                self._active_traj = {
                    "x": fb["x"],
                    "y": fb["y"],
                    "yaw": fb["yaw"],
                    "v": fb["v"],
                    "a_lon": fb["a_lon"],
                }
            else:
                lu_idx = self.shield.select_least_unsafe_candidate(
                    batch.x, batch.y, batch.yaw, batch.v, reasons, obs_per_step
                )
                if lu_idx is not None:
                    self._last_chosen_idx = lu_idx
                    self._active_traj = {
                        "x": batch.x[lu_idx],
                        "y": batch.y[lu_idx],
                        "yaw": batch.yaw[lu_idx],
                        "v": batch.v[lu_idx],
                        "a_lon": batch.a_lon[lu_idx],
                    }
                else:
                    self._active_traj = {
                        "x": fb["x"],
                        "y": fb["y"],
                        "yaw": fb["yaw"],
                        "v": fb["v"],
                        "a_lon": fb["a_lon"],
                    }
            self.decisions.append("fallback_stop")

        self._active_start_step = t0
        self._last_plan_states = [
            CustomState(
                time_step=t0 + k,
                position=np.array([self._active_traj["x"][k], self._active_traj["y"][k]], dtype=np.float64),
                velocity=float(self._active_traj["v"][k]),
                orientation=float(self._active_traj["yaw"][k]),
                acceleration=float(self._active_traj["a_lon"][k]),
            )
            for k in range(self.horizon_steps + 1)
        ]
        return True

    def step(self, time_step: int) -> bool:
        curr_state = self._recorded_states[-1]
        rel_step = int(curr_state.time_step) - self._t0
        if self._active_traj is None or (rel_step % self.replanning_frequency == 0):
            if not self._plan_from_state(curr_state):
                return False

        offset = int(curr_state.time_step) + 1 - self._active_start_step
        if offset < 0 or offset >= len(self._active_traj["x"]):
            if not self._plan_from_state(curr_state):
                return False
            offset = 1

        next_state = CustomState(
            time_step=int(curr_state.time_step) + 1,
            position=np.array([self._active_traj["x"][offset], self._active_traj["y"][offset]], dtype=np.float64),
            velocity=float(self._active_traj["v"][offset]),
            orientation=float(self._active_traj["yaw"][offset]),
            acceleration=float(self._active_traj["a_lon"][offset]),
        )
        self._recorded_states.append(next_state)
        return True

    def is_goal_reached(self) -> bool:
        if not self._recorded_states or self.planning_problem is None:
            return False
        try:
            return bool(self.planning_problem.goal.is_reached(self._recorded_states[-1]))
        except Exception:
            return False

    def get_recorded_states(self) -> List[Any]:
        return list(self._recorded_states)

    def _states_to_obstacle(self, states: List[CustomState], obs_id: int = 999999) -> DynamicObstacle:
        shape = Rectangle(length=self.ego_length, width=self.ego_width)
        init = states[0]
        if len(states) > 1:
            traj = Trajectory(initial_time_step=int(states[1].time_step), state_list=list(states[1:]))
            pred = TrajectoryPrediction(trajectory=traj, shape=shape)
        else:
            pred = None
        return DynamicObstacle(
            obstacle_id=obs_id,
            obstacle_type=ObstacleType.CAR,
            obstacle_shape=shape,
            initial_state=init,
            prediction=pred,
        )

    def get_ego_dynamic_obstacle(self) -> DynamicObstacle:
        return self._states_to_obstacle(self._recorded_states)

    def get_visualization_bundle(
        self, time_step: int
    ) -> Tuple[Optional[DynamicObstacle], List[Any], Optional[np.ndarray]]:
        ego_plan = self._states_to_obstacle(self._last_plan_states) if self._last_plan_states else None
        ref = self.frenet.pts if self.frenet is not None else None
        return ego_plan, [], ref
