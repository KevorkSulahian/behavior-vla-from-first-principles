"""Shared visual identity for every course figure.

Palette: the validated categorical reference palette (dataviz skill, light mode), slots 1-6 in fixed order.
Validated 2026-11-25 with validate_palette.js: lightness, chroma, adjacent CVD (worst dE 9.1) and normal-vision
(worst dE 19.6) all PASS. Contrast WARN for aqua/yellow/magenta -> figures must carry direct labels or a table.
The old palette FAILED (green right arm vs red left gripper: deutan dE 1.2).
"""

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]  # fixed order, never cycled
GROUP_COLORS = {"base": SERIES[0], "torso": SERIES[1], "left_arm": SERIES[2], "left_gripper": SERIES[3],
                "right_arm": SERIES[4], "right_gripper": SERIES[5]}
GROUP_SLICES = {"base": slice(0, 3), "torso": slice(3, 7), "left_arm": slice(7, 14), "left_gripper": slice(14, 15),
                "right_arm": slice(15, 22), "right_gripper": slice(22, 23)}
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ("#2a78d6", "#e6e6e3", "#eb6834")  # cool pole, neutral gray midpoint, warm pole
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8984", "grid": "#e6e6e3", "surface": "#fcfcfb"}


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("course_div", list(DIVERGING))


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("course_seq", SEQ_BLUE)


def apply_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK["muted"], "axes.labelcolor": INK["secondary"], "xtick.color": INK["secondary"],
        "ytick.color": INK["secondary"], "text.color": INK["primary"], "axes.grid": True, "grid.color": INK["grid"],
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "axes.prop_cycle": plt.cycler(color=SERIES),
        "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    })
