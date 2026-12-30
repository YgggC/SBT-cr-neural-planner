"""Render side-by-side comparison GIFs across multiple CommonRoad planners."""

from pathlib import Path
from typing import Any, Dict, List
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from commonroad.geometry.shape import Rectangle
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
        "rule_lattice": "#ff7f0e",
        "neural_lattice": "#2ca02c",
    }

    frames: List[Image.Image] = []
    fig_w = 5.0 * len(names)
    fig, axes = plt.subplots(1, len(names), figsize=(fig_w, 4.6), dpi=90)
    if len(names) == 1:
        axes = [axes]

    for k in range(0, max_len, stride):
        for ax, name in zip(axes, names):
            ax.clear()
            st_list = planner_states[name]
            idx = min(k, len(st_list) - 1)
            st = st_list[idx]
            t_step = int(st.time_step)

            cx, cy = float(st.position[0]), float(st.position[1])
            yaw = float(getattr(st, "orientation", 0.0))
            vel = float(getattr(st, "velocity", 0.0))

            rnd = Renderer(ax=ax, plot_limits=[cx - view_radius, cx + view_radius, cy - view_radius * 0.8, cy + view_radius * 0.8])
            rnd.draw_params.time_begin = t_step
            rnd.draw_params.dynamic_obstacle.draw_icon = False
            rnd.draw_params.dynamic_obstacle.show_label = False
            scenario.draw(rnd)
            planning_problem.goal.draw(rnd)
            rnd.render()

            # Reference path
            if reference_path is not None and len(reference_path) > 1:
                ax.plot(reference_path[:, 0], reference_path[:, 1], "--", color="#666666", linewidth=1.0, alpha=0.6)

            # Executed trace so far
            trace = np.array([s.position for s in st_list[: idx + 1]], dtype=np.float64)
            col = colors.get(name, "#d62728")
            ax.plot(trace[:, 0], trace[:, 1], "-", color=col, linewidth=2.2, alpha=0.9)

            # Draw ego oriented rectangle
            hl, hw = 0.5 * ego_length, 0.5 * ego_width
            corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]])
            c, s = np.cos(yaw), np.sin(yaw)
            rot = np.array([[c, -s], [s, c]])
            poly = corners @ rot.T + np.array([cx, cy])
            ax.fill(poly[:, 0], poly[:, 1], color=col, alpha=0.85, zorder=30)
            ax.plot(poly[:, 0], poly[:, 1], color="black", linewidth=0.8, zorder=31)

            ax.set_title(f"{name} | t={t_step*scenario.dt:.1f}s | v={vel:.1f} m/s", fontsize=10)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(str(scenario.scenario_id), fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.94])

        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB").copy())
        buf.close()

    plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(40, int(1000 / fps))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"Saved comparison GIF ({len(frames)} frames) -> {out_path}")
