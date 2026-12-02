"""Render the book's silent math animations with Matplotlib and FFmpeg."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from figs_extra import FLOW_TRACERS, flow_snapshot_trajectory  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "animations"
BG, INK, GRID = "#101828", "#e5ecfa", "#293952"
BLUE, GOLD, TEAL = "#72b7ff", "#ffcf70", "#6be1c4"


def canvas(title, subtitle, limits):
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.14, right=0.86, top=0.77, bottom=0.21)
    fig.text(0.5, 0.91, title, ha="center", color=INK, fontsize=25, weight="bold")
    fig.text(0.5, 0.84, subtitle, ha="center", color=INK, fontsize=13)
    caption = fig.text(0.5, 0.11, "", ha="center", color=GOLD, fontsize=17)
    ax.set(xlim=limits[:2], ylim=limits[2:], aspect="equal", facecolor=BG)
    ax.grid(color=GRID, alpha=0.75)
    ax.axhline(0, color=INK, alpha=0.45, lw=1)
    ax.axvline(0, color=INK, alpha=0.45, lw=1)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig, ax, caption


def cholesky(writer):
    fig, ax, caption = canvas(
        "How Cholesky creates correlation",
        "The same samples move together with two transformed basis vectors",
        (-5, 5, -3.8, 3.8),
    )
    angles = np.linspace(0, 2 * np.pi, 181)
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.random.default_rng(6).normal(size=(320, 2))
    cloud = ax.scatter(*points.T, s=12, color=BLUE, alpha=0.48, linewidths=0)
    contour, = ax.plot(*ring.T, color=INK, lw=1.4, alpha=0.8)
    basis = ax.quiver([0, 0], [0, 0], [1, 0], [0, 1], color=[GOLD, TEAL],
                      angles="xy", scale_units="xy", scale=1, width=0.009)
    fig.text(0.5, 0.038, "Gold = first column   •   Teal = second column   •   Outline = unit circle mapped by the factor",
             ha="center", color=INK, fontsize=10)
    diagonal = np.diag([2., np.sqrt(2)])
    factor = np.linalg.cholesky([[4., 2.], [2., 3.]])
    ticks = np.interp(np.arange(192), [0, 28, 70, 94, 139, 191], [0, 0, 1, 1, 2, 2])
    with writer.saving(fig, OUT / "cholesky-basis.mp4", dpi=100):
        for tick in ticks:
            if tick == 0:
                matrix, text = np.eye(2), "Start with independent noise"
            elif tick <= 1:
                matrix = (1 - tick) * np.eye(2) + tick * diagonal
                text = "Scale the two coordinates"
            else:
                matrix = (2 - tick) * diagonal + (tick - 1) * factor
                text = "Reuse the first draw in the second coordinate"
            cloud.set_offsets(points @ matrix.T)
            contour.set_data(*(ring @ matrix.T).T)
            basis.set_UVC(*matrix)
            caption.set_text(text)
            writer.grab_frame()
    plt.close(fig)


def flow(writer):
    times, trajectory = flow_snapshot_trajectory()
    fig, ax, caption = canvas(
        "Euler steps turn noise into structure",
        "Twenty updates of an analytic two-moons velocity field",
        (-2.8, 3.3, -2.35, 2.35),
    )
    cloud = ax.scatter(*trajectory[0].T, s=9, color=BLUE, alpha=0.65, linewidths=0)
    indices = list(FLOW_TRACERS)
    highlights = ax.scatter(*trajectory[0, indices].T, s=32, color=GOLD, zorder=4)
    tails = [ax.plot([], [], color=GOLD, lw=1, alpha=0.55)[0] for _ in indices]
    fig.text(0.5, 0.038, "Gold markers track the same samples  •  Time runs backward from noise to data",
             ha="center", color=INK, fontsize=10)
    with writer.saving(fig, OUT / "flow-euler.mp4", dpi=100):
        for step, (time, points) in enumerate(zip(times, trajectory, strict=True)):
            cloud.set_offsets(points)
            highlights.set_offsets(points[indices])
            for tail, index in zip(tails, indices, strict=True):
                tail.set_data(*trajectory[:step + 1, index].T)
            caption.set_text(f"Step {step:02d}/20    |    t = {time:.2f}")
            for _ in range(24 if step in (0, 20) else 6):
                writer.grab_frame()
    plt.close(fig)


def camera_transform(writer):
    fig, ax, caption = canvas(
        "From camera frame to robot frame",
        "Worked example · camera x points along robot y",
        (-1, 3.2, -0.8, 2.7),
    )
    caption.set_y(0.079)
    ax.set_xlabel("Robot x (m)", color=INK)
    ax.set_ylabel("Robot y (m)", color=INK)
    ax.scatter([1], [0], color=TEAL, s=50)
    ax.annotate("Camera origin (1, 0)", (1, 0), (1.17, -0.36), color=TEAL)
    ax.scatter([1], [2], facecolors="none", edgecolors=GOLD, s=100)
    ax.annotate("Target (1, 2)", (1, 2), (1.2, 2.08), color=GOLD)
    arrow = ax.annotate("", (2, 0), (0, 0), arrowprops={"arrowstyle": "-|>", "lw": 3, "color": GOLD})
    stage = np.interp(np.arange(192), [0, 27, 70, 95, 144, 191], [0, 0, 1, 1, 2, 2])
    with writer.saving(fig, OUT / "camera-transform.mp4", dpi=100):
        for amount in stage:
            angle = min(amount, 1) * np.pi / 2
            origin = (max(amount - 1, 0), 0)
            tip = (origin[0] + 2*np.cos(angle), 2*np.sin(angle))
            arrow.xy = tip
            arrow.set_position(origin)
            caption.set_text("Read camera vector (2, 0)" if amount == 0 else
                             "Rotate into robot axes" if amount <= 1 else "Add the camera origin")
            writer.grab_frame()
    plt.close(fig)


def attention_mask(writer):
    fig, ax, caption = canvas(
        "Where does a masked key’s weight go?",
        "One query · unnormalized masses [1, 2, 1] · values [0, 3, 8]",
        (-0.55, 2.55, 0, 0.68),
    )
    ax.set_aspect("auto")
    ax.set_xticks([0, 1, 2], ["Key 0 · value 0", "Key 1 · value 3", "Key 2 · value 8"])
    ax.set_ylabel("Normalized attention weight", color=INK)
    bars = ax.bar([0, 1, 2], [0.25, 0.5, 0.25], width=0.55, color=[BLUE, GOLD, BLUE])
    labels = [ax.text(i, 0.59, "", color=INK, ha="center", fontsize=15) for i in range(3)]
    with writer.saving(fig, OUT / "attention-mask.mp4", dpi=100):
        for frame in range(144):
            masked = frame >= 72
            weights = (0.5, 0.0, 0.5) if masked else (0.25, 0.5, 0.25)
            for bar, label, weight in zip(bars, labels, weights, strict=True):
                bar.set_height(weight)
                label.set_text(f"{weight:.2f}")
            caption.set_text("Middle key hidden · output = 4.0" if masked else "All keys visible · output = 3.5")
            writer.grab_frame()
    plt.close(fig)


def chunk_handoff(writer):
    fig, ax, caption = canvas(
        "When does the replacement take over?",
        "A two-tick delay · the old chunk keeps executing while the new one computes",
        (-0.45, 4.45, -0.45, 4.45),
    )
    ax.set_xticks(range(5))
    caption.set_y(0.079)
    ax.set_xlabel("Execution tick", color=INK)
    ax.set_ylabel("Command value", color=INK)
    ax.plot([0, 1, 2, 3], [0, 1, 2, 3], ls=":", lw=2, color=BLUE, label="Old plan")
    executed, = ax.plot([], [], "o-", ms=8, lw=2, color=BLUE, label="Old commands executed")
    replacement, = ax.plot([], [], "o-", ms=8, lw=2, color=GOLD, label="Replacement")
    cursor = ax.axvline(0, color=INK, alpha=0.55, ls="--")
    ax.legend(loc="upper left", facecolor=BG, labelcolor=INK, edgecolor=GRID, fontsize=9)
    fig.text(0.5, 0.035, "Compare the command at tick 2 with the last committed command at tick 1.",
             ha="center", color=INK, fontsize=10)
    with writer.saving(fig, OUT / "chunk-handoff.mp4", dpi=100):
        for tick in range(4):
            executed.set_data(range(min(tick + 1, 2)), range(min(tick + 1, 2)))
            cursor.set_xdata([tick, tick])
            if tick >= 2:
                replacement.set_data([2, 3, 4], [1, 2, 3])
            caption.set_text((
                "Tick 0 · observe and request a new chunk",
                "Tick 1 · still executing the old chunk",
                "Tick 2 · switch, boundary jump = 0",
                "A zero jump can repeat the previous command",
            )[tick])
            for _ in range(44):
                writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for scene in (cholesky, flow, camera_transform, attention_mask, chunk_handoff):
        scene(FFMpegWriter(fps=24, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21"]))
