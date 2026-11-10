"""
Simulation of a German Autobahn (Highway) Exit Scenario in CommonRoad.
Scenario:
- 2-lane Main Carriageway (Right lane + Left overtaking lane) according to German standards (RAA, lane width 3.75 m)
- Deceleration Lane (Ausfädelungsstreifen) + Curving Exit Ramp (Ausfahrt)
- A slow-moving NPC vehicle in the right lane
- Ego vehicle:
  1. Starts in right lane behind the slow NPC
  2. Changes to left overtaking lane (compliant with German Rechtsüberholverbot)
  3. Overtakes the NPC
  4. Changes back to the right lane ahead of the NPC
  5. Enters the deceleration lane and smoothly takes the exit ramp
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure local commonroad package can be imported if needed
script_dir = os.path.dirname(os.path.abspath(__file__))
commonroad_pkg_path = os.path.join(script_dir, "commonroad_io-master")
if os.path.exists(commonroad_pkg_path) and commonroad_pkg_path not in sys.path:
    sys.path.insert(0, commonroad_pkg_path)

# Compatibility fix for Matplotlib >= 3.9 where mtext is not exported by matplotlib.axes
import matplotlib.axes
import matplotlib.text
if not hasattr(matplotlib.axes, 'mtext'):
    matplotlib.axes.mtext = matplotlib.text

from commonroad.scenario.scenario import Scenario, ScenarioID, Tag, Location
from commonroad.scenario.lanelet import Lanelet, LaneletNetwork, LaneletType, LineMarking, RoadUser
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.state import InitialState, CustomState, STState
from commonroad.scenario.trajectory import Trajectory
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.geometry.shape import Rectangle
from commonroad.planning.planning_problem import PlanningProblem, PlanningProblemSet
from commonroad.planning.goal import GoalRegion
from commonroad.common.util import Interval, AngleInterval
from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
from commonroad.visualization.mp_renderer import MPRenderer


def create_autobahn_lanelet_network() -> LaneletNetwork:
    """
    Builds the German Autobahn geometry:
    - Lane 101: Main Right Lane (x: 0 -> 300, y: -3.75 -> 0, center = -1.875)
    - Lane 102: Main Left Passing Lane (x: 0 -> 300, y: 0 -> 3.75, center = 1.875)
    - Lane 103: Deceleration Lane (x: 120 -> 210, y: -7.5 -> -3.75, center = -5.625)
    - Lane 104: Exit Ramp (x: 210 -> 300, curving downwards from y = -5.625 to -22.0)
    """
    network = LaneletNetwork()
    lane_width = 3.75

    # 1. Main Left Lane (Lanelet 102) - Overtaking lane
    x_main = np.linspace(0.0, 300.0, 61)
    left_102 = np.column_stack([x_main, np.full_like(x_main, lane_width)])
    center_102 = np.column_stack([x_main, np.full_like(x_main, lane_width / 2.0)])
    right_102 = np.column_stack([x_main, np.zeros_like(x_main)])

    # 2. Main Right Lane (Lanelet 101) - Driving lane
    left_101 = np.column_stack([x_main, np.zeros_like(x_main)])
    center_101 = np.column_stack([x_main, np.full_like(x_main, -lane_width / 2.0)])
    right_101 = np.column_stack([x_main, np.full_like(x_main, -lane_width)])

    # 3. Deceleration Lane (Lanelet 103) - Parallel to right lane (x: 120 -> 210)
    x_decel = np.linspace(120.0, 210.0, 25)
    left_103 = np.column_stack([x_decel, np.full_like(x_decel, -lane_width)])
    center_103 = np.column_stack([x_decel, np.full_like(x_decel, -1.5 * lane_width)])
    right_103 = np.column_stack([x_decel, np.full_like(x_decel, -2.0 * lane_width)])

    # 4. Exit Ramp (Lanelet 104) - Curves out to the right (x: 210 -> 300)
    x_ramp = np.linspace(210.0, 300.0, 30)
    # Smooth quadratic / sinusoidal divergence to the right
    progress = (x_ramp - 210.0) / (300.0 - 210.0)
    delta_y = - 18.0 * (progress ** 1.6)  # Curving right
    center_y_ramp = -1.5 * lane_width + delta_y
    center_104 = np.column_stack([x_ramp, center_y_ramp])

    # Compute normal offsets for boundaries
    dx = np.gradient(x_ramp)
    dy = np.gradient(center_y_ramp)
    norm = np.hypot(dx, dy)
    nx = -dy / norm
    ny = dx / norm

    left_104 = center_104 + np.column_stack([nx, ny]) * (lane_width / 2.0)
    right_104 = center_104 - np.column_stack([nx, ny]) * (lane_width / 2.0)

    # Instantiate Lanelet objects
    lanelet_102 = Lanelet(
        left_vertices=left_102,
        center_vertices=center_102,
        right_vertices=right_102,
        lanelet_id=102,
        adjacent_right=101,
        adjacent_right_same_direction=True,
        line_marking_left_vertices=LineMarking.SOLID,
        line_marking_right_vertices=LineMarking.DASHED,
        lanelet_type={LaneletType.HIGHWAY, LaneletType.MAIN_CARRIAGE_WAY},
    )

    lanelet_101 = Lanelet(
        left_vertices=left_101,
        center_vertices=center_101,
        right_vertices=right_101,
        lanelet_id=101,
        adjacent_left=102,
        adjacent_left_same_direction=True,
        adjacent_right=103,
        adjacent_right_same_direction=True,
        line_marking_left_vertices=LineMarking.DASHED,
        line_marking_right_vertices=LineMarking.BROAD_DASHED,  # German Autobahn Ausfädelung marking
        lanelet_type={LaneletType.HIGHWAY, LaneletType.MAIN_CARRIAGE_WAY},
    )

    lanelet_103 = Lanelet(
        left_vertices=left_103,
        center_vertices=center_103,
        right_vertices=right_103,
        lanelet_id=103,
        adjacent_left=101,
        adjacent_left_same_direction=True,
        successor=[104],
        line_marking_left_vertices=LineMarking.BROAD_DASHED,
        line_marking_right_vertices=LineMarking.SOLID,
        lanelet_type={LaneletType.HIGHWAY, LaneletType.EXIT_RAMP},
    )

    lanelet_104 = Lanelet(
        left_vertices=left_104,
        center_vertices=center_104,
        right_vertices=right_104,
        lanelet_id=104,
        predecessor=[103],
        line_marking_left_vertices=LineMarking.SOLID,
        line_marking_right_vertices=LineMarking.SOLID,
        lanelet_type={LaneletType.HIGHWAY, LaneletType.EXIT_RAMP},
    )

    network.add_lanelet(lanelet_101)
    network.add_lanelet(lanelet_102)
    network.add_lanelet(lanelet_103)
    network.add_lanelet(lanelet_104)

    return network


def create_slow_npc(scenario: Scenario, total_steps: int = 95) -> DynamicObstacle:
    """
    Creates a slow-moving NPC vehicle (e.g. truck/slow car) in the right lane (y = -1.875).
    Speed: 20 m/s (72 km/h). Starts at x = 40 m.
    """
    dt = scenario.dt
    v_npc = 20.0
    x_init = 40.0
    y_init = -1.875

    npc_shape = Rectangle(width=2.2, length=6.0)  # Moderate truck/van
    npc_initial_state = InitialState(
        position=np.array([x_init, y_init]),
        velocity=v_npc,
        orientation=0.0,
        time_step=0,
        acceleration=0.0,
        yaw_rate=0.0,
        slip_angle=0.0,
    )

    state_list = []
    for step in range(1, total_steps + 1):
        t = step * dt
        x_t = x_init + v_npc * t
        state_list.append(
            CustomState(
                position=np.array([x_t, y_init]),
                velocity=v_npc,
                orientation=0.0,
                time_step=step,
            )
        )

    trajectory = Trajectory(initial_time_step=1, state_list=state_list)
    prediction = TrajectoryPrediction(trajectory=trajectory, shape=npc_shape)

    npc_obstacle = DynamicObstacle(
        obstacle_id=scenario.generate_object_id(),
        obstacle_type=ObstacleType.TRUCK,
        obstacle_shape=npc_shape,
        initial_state=npc_initial_state,
        prediction=prediction,
    )
    return npc_obstacle


def generate_ego_trajectory(total_steps: int = 95, dt: float = 0.1):
    """
    Generates Ego vehicle's full overtaking and exiting trajectory.
    Phases:
      1. t in [0.0, 2.5]s: Lane change Right -> Left (y: -1.875 -> 1.875)
      2. t in [2.5, 4.5]s: Cruising in Left Lane at ~33 m/s, passing NPC
      3. t in [4.5, 6.5]s: Lane change Left -> Right (y: 1.875 -> -1.875) ahead of NPC
      4. t in [6.5, 9.5]s: Entering Deceleration lane (y -> -5.625) & curving into exit ramp (y -> -21.0)
    """
    times = np.linspace(0, total_steps * dt, total_steps + 1)
    xs, ys, vs, yaws = [], [], [], []

    # Target speeds
    v_cruise = 33.0   # ~119 km/h on Autobahn
    v_exit = 18.0     # ~65 km/h on exit ramp

    x_curr = 0.0
    for i, t in enumerate(times):
        # 1. Lateral profile y(t)
        if t <= 2.5:
            # Lane change to left (y: -1.875 -> +1.875)
            tau = t / 2.5
            s = 0.5 * (1 - np.cos(np.pi * tau))
            y_t = -1.875 + 3.75 * s
            v_t = 31.0 + 2.0 * s
        elif t <= 4.5:
            # Stay in left lane, overtaking
            y_t = 1.875
            v_t = v_cruise
        elif t <= 6.5:
            # Lane change back to right lane (y: +1.875 -> -1.875)
            tau = (t - 4.5) / 2.0
            s = 0.5 * (1 - np.cos(np.pi * tau))
            y_t = 1.875 - 3.75 * s
            v_t = v_cruise
        elif t <= 7.5:
            # Transition into deceleration lane (y: -1.875 -> -5.625)
            tau = (t - 6.5) / 1.0
            s = 0.5 * (1 - np.cos(np.pi * tau))
            y_t = -1.875 - 3.75 * s
            v_t = v_cruise - (v_cruise - 25.0) * s
        else:
            # Follow exit ramp curving right (y: -5.625 -> -21.0)
            tau = (t - 7.5) / 2.0
            y_t = -5.625 - 15.5 * (tau ** 1.5)
            v_t = 25.0 - (25.0 - v_exit) * tau

        if i > 0:
            dt_step = times[i] - times[i - 1]
            x_curr += v_t * dt_step

        xs.append(x_curr)
        ys.append(y_t)
        vs.append(v_t)

    xs = np.array(xs)
    ys = np.array(ys)
    vs = np.array(vs)

    # Compute yaw orientation
    dx = np.gradient(xs)
    dy = np.gradient(ys)
    yaws = np.arctan2(dy, dx)

    # Initial state
    ego_initial_state = InitialState(
        position=np.array([xs[0], ys[0]]),
        velocity=vs[0],
        orientation=yaws[0],
        time_step=0,
        acceleration=0.0,
        yaw_rate=0.0,
        slip_angle=0.0,
    )

    # State list for steps 1..total_steps
    state_list = []
    for step in range(1, total_steps + 1):
        state_list.append(
            CustomState(
                position=np.array([xs[step], ys[step]]),
                velocity=vs[step],
                orientation=yaws[step],
                time_step=step,
            )
        )

    ego_trajectory = Trajectory(initial_time_step=1, state_list=state_list)
    return ego_initial_state, ego_trajectory, xs, ys, vs


def build_scenario_and_planning_problem():
    dt = 0.1
    scenario_id = ScenarioID(
        cooperative=False,
        country_id="DEU",
        map_name="AutobahnExit",
        map_id=1,
        configuration_id=1,
        obstacle_behavior="T",
        prediction_id=1,
    )

    scenario = Scenario(
        dt=dt,
        scenario_id=scenario_id,
        author="Antigravity",
        tags={Tag.HIGHWAY, Tag.INTERSTATE, Tag.SLIP_ROAD, Tag.LANE_CHANGE, Tag.MULTI_LANE},
        affiliation="Automated Vehicle Testing",
        source="Synthetic German Autobahn Exit Scenario",
    )

    # 1. Add Lanelet Network
    lanelet_network = create_autobahn_lanelet_network()
    scenario.add_objects(lanelet_network)

    # 2. Add Slow NPC
    total_steps = 95  # 9.5 seconds
    slow_npc = create_slow_npc(scenario, total_steps=total_steps)
    scenario.add_objects(slow_npc)

    # 3. Generate Ego Trajectory & Initial State
    ego_init, ego_traj, ego_xs, ego_ys, ego_vs = generate_ego_trajectory(total_steps=total_steps, dt=dt)

    # 4. Create Planning Problem and Goal Region
    # Goal is at the end of the exit ramp (x in [280, 310], y in [-26, -18])
    goal_rect = Rectangle(length=30.0, width=6.0, center=np.array([295.0, -21.0]), orientation=-0.35)
    goal_state = CustomState(
        position=goal_rect,
        velocity=Interval(14.0, 22.0),
        time_step=Interval(80, 100),
    )
    goal_region = GoalRegion(state_list=[goal_state])
    planning_problem = PlanningProblem(
        planning_problem_id=1,
        initial_state=ego_init,
        goal_region=goal_region,
    )
    planning_problem_set = PlanningProblemSet([planning_problem])

    return scenario, planning_problem_set, ego_init, ego_traj, slow_npc, (ego_xs, ego_ys, ego_vs)


def plot_and_save(scenario, planning_problem_set, ego_init, ego_traj, slow_npc, ego_data, output_dir="."):
    os.makedirs(output_dir, exist_ok=True)
    ego_xs, ego_ys, ego_vs = ego_data

    # Save to CommonRoad XML
    xml_path = os.path.join(output_dir, f"{str(scenario.scenario_id)}.xml")
    writer = CommonRoadFileWriter(
        scenario=scenario,
        planning_problem_set=planning_problem_set,
        author="Antigravity",
        affiliation="SBT-CPV",
        source="German Autobahn Exit Overtaking Simulation",
        tags=scenario.tags,
    )
    writer.write_to_file(xml_path, OverwriteExistingFile.ALWAYS)
    print(f"Scenario successfully saved to XML: {xml_path}")

    # Plot overview figure
    plt.figure(figsize=(16, 6), dpi=150)
    renderer = MPRenderer()
    scenario.draw(renderer)
    planning_problem_set.draw(renderer)
    renderer.render()

    # Draw trajectories
    npc_positions = np.array([state.position for state in slow_npc.prediction.trajectory.state_list])
    plt.plot(npc_positions[:, 0], npc_positions[:, 1], "r--", linewidth=2.0, label="NPC Slow Truck Trajectory")
    plt.plot(ego_xs, ego_ys, "b-", linewidth=2.5, label="Ego Overtake & Exit Trajectory")

    # Sample snapshots at t = 0s, 3.5s, 6.0s, 9.0s
    sample_steps = [0, 35, 60, 90]
    colors = ["purple", "orange", "green", "blue"]
    for idx, step in enumerate(sample_steps):
        t_sec = step * 0.1
        # Ego pos
        e_x, e_y = ego_xs[step], ego_ys[step]
        # NPC pos
        if step == 0:
            n_x, n_y = slow_npc.initial_state.position
        else:
            n_x, n_y = slow_npc.prediction.trajectory.state_list[step - 1].position

        plt.scatter(e_x, e_y, color=colors[idx], s=70, zorder=5)
        plt.scatter(n_x, n_y, color=colors[idx], marker="s", s=60, zorder=5)
        plt.text(e_x, e_y + 1.2, f"Ego ({t_sec:.1f}s)", fontsize=8, color=colors[idx], fontweight="bold")
        plt.text(n_x, n_y - 1.8, f"NPC ({t_sec:.1f}s)", fontsize=8, color="red")

    plt.title("German Autobahn Exit Scenario: Ego Overtakes Slow NPC and Exits Ramp", fontsize=14, fontweight="bold")
    plt.xlabel("Longitudinal Distance x [m]", fontsize=11)
    plt.ylabel("Lateral Position y [m]", fontsize=11)
    plt.axis("equal")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper left")

    overview_img_path = os.path.join(output_dir, "autobahn_exit_scenario_overview.png")
    plt.tight_layout()
    plt.savefig(overview_img_path)
    plt.close()
    print(f"Overview figure saved to: {overview_img_path}")


if __name__ == "__main__":
    scenario, pp_set, ego_init, ego_traj, slow_npc, ego_data = build_scenario_and_planning_problem()
    plot_and_save(scenario, pp_set, ego_init, ego_traj, slow_npc, ego_data, output_dir=script_dir)
    print("Done! Scenario generation completed.")

