"""Draw the README's benchmark workflow. Run with python docs/make_flowchart.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Polygon

# All coordinates and type sizes are in points. The title sits above the workflow.
WIDTH, HEIGHT, TITLE_HEIGHT = 1000, 770, 54
INK, MUTED, LINE = "#132b45", "#435b72", "#698096"
BLUE, ORANGE, TEAL = "#155ab4", "#a5450d", "#006e60"


def panel(ax, x, y, w, h, fill, border="none"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=14",
            facecolor=fill, edgecolor=border, linewidth=1.3,
        )
    )


def label(ax, x, y, text, size=17, color=INK, *, bold=False, code=False, align="center"):
    ax.text(
        x, y, text, ha=align, va="center", color=color, fontsize=size,
        family="DejaVu Sans Mono" if code else "DejaVu Sans",
        weight="bold" if bold else "normal",
    )


def line(ax, points, color=LINE, width=2, **kwargs):
    ax.plot(*zip(*points), color=color, lw=width, solid_capstyle="round", **kwargs)


def arrow(ax, points, color=LINE):
    """Connect the given points with a small arrowhead along the last segment."""
    ax.annotate(
        "", xy=points[-1], xytext=points[-2],
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=2, mutation_scale=16, shrinkA=0, shrinkB=0,
        ),
    )
    if len(points) > 2:
        line(ax, points[:-1], color)


def launch(ax):
    label(ax, 22, -15, "How a MOBS benchmark runs", 26, bold=True, align="left")
    label(ax, 978, -13, "Stokes pipe flow example", 19, MUTED, align="right")
    panel(ax, 20, 20, 960, 104, INK)
    for x, name, description in [
        (250, "run.py", "Choose a case and a method"),
        (750, "mobs/cases/runner.py", "Load the case settings from configs/"),
    ]:
        label(ax, x, 53, name, 22, "#9edbff", code=True, bold=True)
        label(ax, x, 90, description, 19, "white")
    arrow(ax, [(452, 72), (548, 72)], "#9edbff")
    # The chosen case determines which of the two paths is taken.
    line(ax, [(500, 124), (500, 146)])
    for x in (250, 750):
        arrow(ax, [(500, 146), (x, 146), (x, 167)])


def pipe(ax, x, y, color, *, flow=False, inverse=False):
    """Illustrate a narrowing, with schematic streamlines or velocity samples."""
    s = np.linspace(-1, 1, 161)
    xs = x + 81 * s
    neck = np.exp(-6 * s**2)
    radius = 35 - 16 * neck
    ax.fill_between(xs, y - radius, y + radius, color=color, alpha=0.07, lw=0)
    for side in (-1, 1):
        ax.plot(xs, y + side * radius, lw=2.5, color=color)
        if inverse and not flow:
            for depth in (7, 23):
                ax.plot(xs, y + side * (35 - depth * neck), lw=1.5, ls="--", color=color)
    if flow:
        for fraction in (-0.65, -0.32, 0, 0.32, 0.65):
            ys = y + fraction * radius
            ax.plot(xs, ys, color=color, lw=1.4)
            i = 76 if fraction == 0 else (46 if abs(fraction) > 0.5 else 108)
            ax.annotate(
                "", xy=(xs[i + 6], ys[i + 6]), xytext=(xs[i], ys[i]),
                arrowprops=dict(arrowstyle="-|>", color=color, mutation_scale=11, lw=1.3,
                                shrinkA=0, shrinkB=0),
            )
        if inverse:
            ax.scatter(
                x + np.array([-62, -49, -19, 16, 48, 64]),
                y + np.array([11, -20, -7, 7, -10, 21]),
                s=66, c=INK, ec="white", lw=1.4, zorder=3,
            )
    elif inverse:
        label(ax, x, y, "?", 18, color, bold=True)
    else:
        arrow(ax, [(x, y), (x, y - 16)], color)
        arrow(ax, [(x, y), (x, y + 16)], color)


def solve(ax):
    for inverse, x, color, fill, border in [
        (False, 250, BLUE, "#eff6ff", "#bed8f7"),
        (True, 750, ORANGE, "#fff5ea", "#f2cfac"),
    ]:
        panel(ax, x - 230, 170, 460, 254, fill, border)
        label(ax, x, 204, "Inverse" if inverse else "Forward", 24, color, bold=True)
        description = "Infer inputs from observations" if inverse else "Predict from known inputs"
        label(ax, x, 237, description, 19, bold=True)
        pipe(ax, x - 117, 305, color, inverse=inverse)
        pipe(ax, x + 117, 305, color, flow=True, inverse=inverse)
        y = 297 if inverse else 305
        arrow(ax, [(x - 24, y), (x + 24, y)], color)
        if inverse:
            arrow(ax, [(x + 24, 313), (x - 24, 313)], color)
        label(ax, x - 117, 365, "Trial pipe shape" if inverse else "Known pipe shape", 16, color)
        label(ax, x + 117, 365, "Flow and sensor data" if inverse else "Predicted flow", 16, color)
        if inverse:
            label(ax, x, 398, "outer.py adjusts the narrowing to fit the data", 17)
        else:
            label(ax, x, 398, "Compute velocity throughout the pipe", 17)
        arrow(ax, [(x, 424), (x, 465)])


def results(ax):
    panel(ax, 20, 468, 960, 106, "#f5f8fc", "#d0dbe7")
    # Folder tab and outline beside the name of the command-line option.
    ax.add_patch(
        Polygon(
            [(102, 498), (117, 498), (123, 505), (146, 505), (146, 530), (102, 530)],
            closed=True, facecolor="#e2ecf6", edgecolor=MUTED, lw=2, joinstyle="round",
        )
    )
    line(ax, [(102, 509), (146, 509)], MUTED)
    label(ax, 124, 550, "--output", 16, MUTED, code=True, bold=True)
    line(ax, [(220, 488), (220, 554)], "#ccd8e4", 1.5)
    for x, filename, meaning in [
        (358, "checkpoint.npz", "Saved solution"),
        (610, "protocol.json", "Run settings"),
        (853, "summary.json", "Results and timing"),
    ]:
        label(ax, x, 505, filename, 19, code=True, bold=True)
        label(ax, x, 539, meaning, 17, MUTED)
    arrow(ax, [(500, 574), (500, 615)])


def evaluate(ax):
    panel(ax, 20, 618, 960, 94, "#e9f8f4", "#b4e1d6")
    for x, name, description in [
        (150, "validation.npz", "Full reference"),
        (500, "evaluate.py", "Compare with saved solution on CPU"),
        (850, "evaluation.json", "Error measurements"),
    ]:
        label(ax, x, 648, name, 20, TEAL, bold=True, code=True)
        label(ax, x, 683, description, 17)
    for x in (278, 722):
        arrow(ax, [(x - 22, 665), (x + 22, 665)], TEAL)
    label(ax, 337, 742, "reproduce.py", 17, code=True, bold=True, align="right")
    label(ax, 353, 742, "runs and evaluates a group of cases automatically.", 17, MUTED,
          align="left")


def build_flowchart(output_path, *, dpi=180):
    """Render the complete workflow without requiring a display."""
    fig = Figure(figsize=(WIDTH / 72, (HEIGHT + TITLE_HEIGHT) / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, -TITLE_HEIGHT))
    ax.set_axis_off()
    launch(ax)
    solve(ax)
    results(ax)
    evaluate(ax)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)


def main():
    """Regenerate docs/architecture.png next to this script."""
    out = Path(__file__).resolve().with_name("architecture.png")
    build_flowchart(out)
    print(f"Saved architecture diagram to {out}")


if __name__ == "__main__":
    main()
