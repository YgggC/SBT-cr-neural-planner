"""Closed-loop multi-planner benchmark harness against CommonRoad ReactivePlanner."""

import copy
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad_route_planner.reference_path_planner import ReferencePathPlanner
from commonroad_route_planner.route_planner import RoutePlanner
from commonroad_rp.utility.config import ReactivePlannerConfiguration

from src.common.frenet import SmoothFrenet
from src.common.map_utils import MapContext
from .metrics import EpisodeMetrics, evaluate_episode
from .render_gif import render_comparison_gif


def build_rp_config(
    scenario: Any,
    planning_problem: Any,
    replan_freq: int = 3,
    rp_sampling_levels: int = 3,
) -> ReactivePlannerConfiguration:
    """Create a consistent ReactivePlannerConfiguration shared by all planners."""
    cfg = ReactivePlannerConfiguration()
    cfg.planning.dt = float(scenario.dt)
    cfg.planning.replanning_frequency = int(replan_freq)
    cfg.planning.time_steps_computation = 20
    cfg.sampling.t_min = 0.4
    cfg.sampling.num_sampling_levels = int(rp_sampling_levels)
    cfg.sampling.d_min = -4.0
    cfg.sampling.d_max = 4.0
    if hasattr(cfg, "debug"):
        cfg.debug.multiproc = False
    cfg.update(scenario=scenario, planning_problem=planning_problem)
    return cfg


def compute_reference_path(scenario: Any, planning_problem: Any) -> np.ndarray:
    """Compute shortest route reference path shared by all planners on one scenario."""
    routes = RoutePlanner(scenario.lanelet_network, planning_problem).plan_routes()
    rpp = ReferencePathPlanner(scenario.lanelet_network, planning_problem, routes)
    ref = rpp.plan_shortest_reference_path()
    return np.asarray(ref.reference_path, dtype=np.float64)


def infer_max_steps(planning_problem: Any, scenario: Any, hard_cap: int = 150) -> int:
    """Determine episode step limit from planning problem goal time window."""
    t_end = 0
    goal = getattr(planning_problem, "goal", None)
    if goal is not None:
        for gs in goal.state_list:
            ts = getattr(gs, "time_step", None)
            if ts is not None:
                t_end = max(t_end, int(ts.end))
    if t_end <= 0:
        t_end = 100
    t0 = int(planning_problem.initial_state.time_step)
    return min(hard_cap, max(10, t_end - t0))


def run_single_episode(
    scenario: Any,
    planning_problem: Any,
    reference_path: np.ndarray,
    planner: Any,
    config: Any,
    frenet: SmoothFrenet,
    map_ctx: Optional[MapContext],
    max_steps: int,
) -> Tuple[EpisodeMetrics, List[Any]]:
    """Run one planner closed-loop on one scenario."""
    planner.reset(scenario, planning_problem, reference_path, config)
    plan_failed = False
    goal_reached = False
    step_times_ms: List[float] = []

    for step in range(max_steps):
        if planner.is_goal_reached():
            goal_reached = True
            break
        t_start = time.perf_counter()
        ok = planner.step(step)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        step_times_ms.append(elapsed_ms)
        if not ok:
            plan_failed = True
            break
        if planner.is_goal_reached():
            goal_reached = True
            break

    states = planner.get_recorded_states()
    fallback_count = int(getattr(planner, "fallback_count", 0))
    metrics = evaluate_episode(
        scenario=scenario,
        scenario_id=str(scenario.scenario_id),
        planner_name=str(planner.name),
        states=states,
        goal_reached=goal_reached,
        plan_failed=plan_failed,
        fallback_count=fallback_count,
        step_times_ms=step_times_ms,
        frenet=frenet,
        map_ctx=map_ctx,
        ego_length=float(config.vehicle.length),
        ego_width=float(config.vehicle.width),
    )
    return metrics, states


def run_benchmark(
    xml_paths: List[Path],
    planner_factories: Dict[str, Callable[[], Any]],
    out_dir: Path = Path("outputs"),
    replan_freq: int = 3,
    max_steps_cap: int = 120,
    render_gif: bool = True,
) -> List[EpisodeMetrics]:
    """Evaluate every planner factory on every XML scenario and save CSV/JSON/GIFs."""
    all_metrics: List[EpisodeMetrics] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for xp in xml_paths:
        print(f"\n=== Scenario: {xp.name} ===", flush=True)
        scenario, pps = CommonRoadFileReader(str(xp)).open()
        pp = list(pps.planning_problem_dict.values())[0]
        try:
            ref_path = compute_reference_path(scenario, pp)
        except Exception as exc:
            print(f"  [skip] Failed to compute reference path: {exc}", flush=True)
            continue

        cfg = build_rp_config(scenario, pp, replan_freq=replan_freq)
        frenet = SmoothFrenet(ref_path, resample_ds=1.5, smooth_window=9)
        map_ctx = MapContext(scenario.lanelet_network, frenet)
        max_steps = infer_max_steps(pp, scenario, hard_cap=max_steps_cap)

        gif_states: Dict[str, List[Any]] = {}
        gif_metrics: Dict[str, EpisodeMetrics] = {}
        for pname, factory in planner_factories.items():
            try:
                planner = factory()
                # Use fresh copies for planners that mutate config or planning_problem initial_state
                pp_p = copy.deepcopy(pp)
                cfg_p = build_rp_config(scenario, pp_p, replan_freq=replan_freq)
                m, states = run_single_episode(
                    scenario, pp_p, ref_path, planner, cfg_p, frenet, map_ctx, max_steps
                )
                all_metrics.append(m)
                gif_states[pname] = states
                gif_metrics[pname] = m
                print(
                    f"  [{pname:14s}] succ={str(m.success):5s} safe={str(m.safe_complete):5s} goal={str(m.goal_reached):5s} "
                    f"coll={str(m.collision):5s} offroad={str(m.off_road):5s} fail={str(m.plan_failed):5s} "
                    f"fb={m.fallback_count:2d} steps={m.steps:3d} v={m.avg_speed_mps:5.2f} "
                    f"alat={m.max_abs_a_lat:4.2f} jerk={m.rms_jerk:4.2f} clr={m.min_clearance_m:4.2f}m "
                    f"rt={m.runtime_mean_ms:5.1f}ms",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [{pname:14s}] ERROR: {exc}")

        if render_gif and gif_states:
            gif_path = out_dir / f"{scenario.scenario_id}_compare.gif"
            try:
                render_comparison_gif(
                    scenario, pp, ref_path, gif_states, gif_path,
                    ego_length=float(cfg.vehicle.length),
                    ego_width=float(cfg.vehicle.width),
                    planner_metrics=gif_metrics,
                )
            except Exception as exc:
                print(f"  [warn] GIF render failed for {scenario.scenario_id}: {exc}")

    # Save CSV & JSON summaries
    if all_metrics:
        rows = [m.to_dict() for m in all_metrics]
        csv_path = out_dir / "benchmark_results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        json_path = out_dir / "benchmark_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"\nSaved benchmark results -> {csv_path} & {json_path}")

        # Aggregate summary per planner
        print("\n=== Aggregate Summary ===")
        by_planner: Dict[str, List[EpisodeMetrics]] = {}
        for m in all_metrics:
            by_planner.setdefault(m.planner, []).append(m)
        for pname, items in by_planner.items():
            n = len(items)
            print(
                f"  {pname:14s} (n={n}) | "
                f"succ={sum(x.success for x in items)/n*100:5.1f}% | "
                f"safe={sum(x.safe_complete for x in items)/n*100:5.1f}% | "
                f"coll={sum(x.collision for x in items)/n*100:5.1f}% | "
                f"offroad={sum(x.off_road for x in items)/n*100:5.1f}% | "
                f"fail={sum(x.plan_failed for x in items)/n*100:5.1f}% | "
                f"avg_v={np.mean([x.avg_speed_mps for x in items]):5.2f} | "
                f"avg_alat={np.mean([x.max_abs_a_lat for x in items]):4.2f} | "
                f"avg_rt={np.mean([x.runtime_mean_ms for x in items]):5.1f}ms"
            )

    return all_metrics
