"""
Adapter wrapping TUM CommonRoad `ReactivePlanner` as a standalone planner.
"""

from typing import Any, List, Optional, Tuple
import numpy as np

from commonroad.scenario.obstacle import DynamicObstacle
from commonroad_rp.reactive_planner import ReactivePlanner
from commonroad_rp.utility.utils_coordinate_system import create_coordinate_system


class ReactivePlannerAdapter:
    """
    Standalone adapter wrapping TUM CommonRoad `ReactivePlanner`.
    Preserves the exact closed-loop replanning behavior of the original optimizer.
    """

    name: str = "reactive"

    def __init__(self, **kwargs: Any):
        self.params = kwargs
        self.scenario = None
        self.planning_problem = None
        self.reference_path: Optional[np.ndarray] = None
        self.config = None
        self.dt: float = 0.1
        self.decisions: List[str] = []
        self._planner: Optional[ReactivePlanner] = None
        self._optimal = None
        self._ego_vehicle = None
        self._sampled_trajectory_bundle = None

    def reset(
        self,
        scenario: Any,
        planning_problem: Any,
        reference_path: np.ndarray,
        config: Any,
    ) -> None:
        self.scenario = scenario
        self.planning_problem = planning_problem
        self.reference_path = np.asarray(reference_path, dtype=float)
        self.config = config
        self.dt = float(config.planning.dt)
        self.decisions = []

        self._planner = ReactivePlanner(config)
        self._planner.set_reference_path(
            coordinate_system=create_coordinate_system(self.reference_path)
        )
        self._planner.record_state_and_input(self._planner.x_0)
        self._optimal = None
        self._ego_vehicle = None
        self._sampled_trajectory_bundle = None

    def step(self, time_step: int) -> bool:
        freq = self.config.planning.replanning_frequency
        plan_new_trajectory = (time_step % freq == 0)

        if plan_new_trajectory:
            self._planner.set_desired_velocity(current_speed=self._planner.x_0.velocity)
            try:
                self._optimal = self._planner.plan()
            except Exception:
                return False
            if self._optimal is None:
                return False

            self._planner.record_state_and_input(self._optimal[0].state_list[1])
            self._planner.reset(
                initial_state_cart=self._planner.record_state_list[-1],
                initial_state_curv=(self._optimal[1][1], self._optimal[2][1]),
                collision_checker=self._planner.collision_checker,
                coordinate_system=self._planner.coordinate_system,
            )
            self._ego_vehicle = self._planner.convert_state_list_to_commonroad_object(
                self._optimal[0].state_list
            )
            self._sampled_trajectory_bundle = self._planner.stored_trajectories
        else:
            temp = time_step % freq
            self._planner.record_state_and_input(self._optimal[0].state_list[1 + temp])
            self._planner.reset(
                initial_state_cart=self._planner.record_state_list[-1],
                initial_state_curv=(self._optimal[1][1 + temp], self._optimal[2][1 + temp]),
                collision_checker=self._planner.collision_checker,
                coordinate_system=self._planner.coordinate_system,
            )
        return True

    def is_goal_reached(self) -> bool:
        return bool(self._planner.goal_reached())

    def get_recorded_states(self) -> List[Any]:
        return list(self._planner.record_state_list)

    def get_ego_dynamic_obstacle(self) -> DynamicObstacle:
        return self._planner.convert_state_list_to_commonroad_object(
            self._planner.record_state_list
        )

    def get_visualization_bundle(
        self, time_step: int
    ) -> Tuple[Optional[DynamicObstacle], List[Any], Optional[np.ndarray]]:
        return (
            self._ego_vehicle,
            self._sampled_trajectory_bundle,
            self._planner.reference_path,
        )
