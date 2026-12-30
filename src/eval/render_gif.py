"""Render side-by-side comparison GIFs across multiple CommonRoad planners."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import io
import matplotlib
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from commonroad.visualization.mp_renderer import MPRenderer as Renderer


def render_comparison_gif(
    scenario: Any,
    planning_problem: Any,
    reference_path: np.ndarray,
    planner_states: Dict[str, List[Any]],
    out_path: Path,
    ego_length: float = 4.5,
    ego_width: float = 1.8,
    stride: int = 2,
    fps: int = 8,
    view_radius: float = 38.0,
    planner_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Create a side-by-side animated GIF comparing executed trajectories of all planners.
    """
    names = list(planner_states.keys())
    if not names:
        return
    max_len = max((len(v) for v in planner_states.values()), default=0)
    if max_len == 0:
        return

    colors = {
        "reactive": "#1f77b4",
        "reactive_upgraded": "#1f77b4",
        "rule_lattice": "#ff7f0e",
        "rule_lattice_cv": "#ff7f0e",
        "neural_lattice": "#2ca02c",
        "neural_v1": "#2ca02c",
        "neural_v1_cv": "#2ca02c",
        "neural_v2": "#9467bd",
        "neural_v2_cv": "#9467bd",
    }

    frames: List[Image.Image] = []
    fig_w = 4.6 * len(names)
    fig, axes = plt.subplots(1, len(names), figsize=(fig_w, 4.6), dpi=95)
    if len(names) == 1:
        axes = [axes]

    frame_indices = list(range(0, max_len, stride))
    if (max_len - 1) not in frame_indices:
        frame_indices.append(max_len - 1)

    for k in frame_indices:
        for ax, name in zip(axes, names):
            ax.clear()
            st_list = planner_states[name]
            finished = k >= len(st_list) - 1
            idx = min(k, len(st_list) - 1)
            st = st_list[idx]
            t_step = int(st.time_step)

            cx, cy = float(st.position[0]), float(st.position[1])
            yaw = float(getattr(st, "orientation", 0.0))
            vel = float(getattr(st, "velocity", 0.0))

            rnd = Renderer(
                ax=ax,
                plot_limits=[cx - view_radius, cx + view_radius, cy - view_radius * 0.8, cy + view_radius * 0.8],
            )
            rnd.draw_params.time_begin = t_step
            rnd.draw_params.dynamic_obstacle.draw_icon = False
            rnd.draw_params.dynamic_obstacle.show_label = False
            if hasattr(rnd.draw_params, "traffic_sign"):
                rnd.draw_params.traffic_sign.draw_traffic_signs = False
                rnd.draw_params.traffic_sign.show_traffic_signs = False
                rnd.draw_params.traffic_sign.show_label = False
            if hasattr(rnd.draw_params, "lanelet_network"):
                ln_p = rnd.draw_params.lanelet_network
                if hasattr(ln_p, "traffic_sign"):
                    ln_p.traffic_sign.draw_traffic_signs = False
                    ln_p.traffic_sign.show_label = False
                if hasattr(ln_p, "traffic_light"):
                    ln_p.traffic_light.draw_traffic_lights = False
                    ln_p.traffic_light.show_label = False
                if hasattr(ln_p, "intersection"):
                    ln_p.intersection.show_label = False
                if hasattr(ln_p, "lanelet"):
                    ln_p.lanelet.show_label = False
            scenario.draw(rnd)
            planning_problem.goal.draw(rnd)
            rnd.render()

            # Reference path
            if reference_path is not None and len(reference_path) > 1:
                ax.plot(reference_path[:, 0], reference_path[:, 1], "--", color="#666666", linewidth=1.0, alpha=0.6)

            # Executed trace so far
            trace = np.array([s.position for s in st_list[: idx + 1]], dtype=np.float64)
            col = colors.get(name, "#d62728")
            ax.plot(trace[:, 0], trace[:, 1], "-", color=col, linewidth=2.3, alpha=0.92, zorder=25)

            # Draw ego oriented rectangle + heading nose
            hl, hw = 0.5 * ego_length, 0.5 * ego_width
            corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]])
            c, s = np.cos(yaw), np.sin(yaw)
            rot = np.array([[c, -s], [s, c]])
            poly = corners @ rot.T + np.array([cx, cy])
            ax.fill(poly[:, 0], poly[:, 1], color=col, alpha=0.88, zorder=30)
            ax.plot(poly[:, 0], poly[:, 1], color="black", linewidth=0.9, zorder=31)
            ax.plot([cx, cx + hl * 1.15 * c], [cy, cy + hl * 1.15 * s], color="white", linewidth=1.5, zorder=32)

            # Status badge when episode for this planner ends or finishes
            status_tag = ""
            if finished and planner_metrics and name in planner_metrics:
                m = planner_metrics[name]
                if getattr(m, "collision", False):
                    status_tag = " [COLLISION]"
                    badge_col = "#d62728"
                elif getattr(m, "plan_failed", False):
                    status_tag = " [PLAN FAIL]"
                    badge_col = "#d62728"
                elif getattr(m, "off_road", False):
                    status_tag = " [OFFROAD]"
                    badge_col = "#d62728"
                elif getattr(m, "success", False):
                    status_tag = " [GOAL OK]"
                    badge_col = "#2ca02c"
                else:
                    status_tag = " [DONE]"
                    badge_col = "#555555"
                ax.text(
                    0.03, 0.96, status_tag.strip(),
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=8.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_col, alpha=0.88, edgecolor="none"),
                    zorder=40,
                )

            ax.set_title(f"{name} | t={t_step*scenario.dt:.1f}s | v={vel:.1f} m/s", fontsize=9.5)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f"{scenario.scenario_id} (step {k}/{max_len-1})", fontsize=11.5, fontweight="bold")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.04, wspace=0.08)

        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB").copy())
        buf.close()

    plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(40, int(1000 / fps))
    # Hold final frame briefly so viewers can read end-of-episode status
    frames_out = frames + [frames[-1]] * 4
    frames_out[0].save(
        out_path,
        save_all=True,
        append_images=frames_out[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"Saved comparison GIF ({len(frames_out)} frames) -> {out_path}")
