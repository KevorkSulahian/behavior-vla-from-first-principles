"""Shared visual identity for every course figure, in a light AND a dark rendering.

Palette: the validated categorical reference palette (dataviz skill), slots 1-6 in fixed order, with its own
selected steps per mode (dark mode is not an automatic flip):
* light, on #ffffff: lightness, chroma, adjacent CVD (worst dE 9.1), normal-vision (worst 19.6) PASS;
  contrast WARN for aqua/yellow/magenta -> figures carry direct labels or a table.
* dark, on the book's #222222 page: ALL checks PASS (worst CVD dE 11.1, normal 20.1, all >= 3:1 contrast).
Validated 2026-11-26 with validate_palette.js.

`set_theme("dark")` mutates the module-level SERIES / GROUP_COLORS / INK / SEQ_BLUE / DIVERGING in place, so code
that imported them sees the active theme. scripts/make_figures.py renders every figure once per theme.
"""

THEMES = {
    "light": {
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"],
        "ink": {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8984", "grid": "#e6e6e3",
                "surface": "#ffffff", "stamp": "#444444", "stamp_synthetic": "#b03a2e"},
        "seq": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
        "div": ["#2a78d6", "#e6e6e3", "#eb6834"],
    },
    "dark": {  # page background of the darkly theme is #222222
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef"],
        "ink": {"primary": "#efefef", "secondary": "#b4b4b4", "muted": "#8c8c8c", "grid": "#3a3a3a",
                "surface": "#222222", "stamp": "#5a5a5a", "stamp_synthetic": "#a8403a"},
        # one hue, dark -> light on a dark surface (magnitude grows toward the light end)
        "seq": ["#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"],
        "div": ["#338ced", "#3a3a3a", "#e76624"],
    },
}
GROUP_ORDER = ["base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"]
GROUP_SLICES = {"base": slice(0, 3), "torso": slice(3, 7), "left_arm": slice(7, 14), "left_gripper": slice(14, 15),
                "right_arm": slice(15, 22), "right_gripper": slice(22, 23)}

SERIES: list = list(THEMES["light"]["series"])  # fixed order, never cycled
GROUP_COLORS: dict = dict(zip(GROUP_ORDER, SERIES, strict=False))
INK: dict = dict(THEMES["light"]["ink"])
SEQ_BLUE: list = list(THEMES["light"]["seq"])
DIVERGING: list = list(THEMES["light"]["div"])  # cool pole, neutral midpoint, warm pole
THEME = {"name": "light"}


def set_theme(name: str = "light"):
    t = THEMES[name]
    SERIES[:] = t["series"]
    GROUP_COLORS.update(zip(GROUP_ORDER, SERIES, strict=False))
    INK.clear(); INK.update(t["ink"])
    SEQ_BLUE[:] = t["seq"]
    DIVERGING[:] = t["div"]
    THEME["name"] = name
    apply_style()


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
        "ytick.color": INK["secondary"], "text.color": INK["primary"], "axes.titlecolor": INK["primary"],
        "axes.grid": True, "grid.color": INK["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "axes.prop_cycle": plt.cycler(color=SERIES), "legend.frameon": False,
        "legend.labelcolor": INK["secondary"], "figure.facecolor": INK["surface"], "axes.facecolor": INK["surface"],
        "savefig.facecolor": INK["surface"], "patch.edgecolor": INK["surface"],
    })


def plotly_template():
    """Theme-neutral Plotly template: transparent backgrounds and mid-grey ink readable on both page themes
    (Plotly charts are HTML, so one rendering serves light and dark; series colours are the light steps,
    which keep >= 3:1 on #222222 except violet at 2.76:1; every Plotly chart carries hover labels)."""
    import plotly.graph_objects as go
    import plotly.io as pio
    t = go.layout.Template()
    t.layout = go.Layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color="#8a8a8a"), colorway=THEMES["light"]["series"],
                         xaxis=dict(gridcolor="rgba(138,138,138,0.25)", zerolinecolor="rgba(138,138,138,0.45)"),
                         yaxis=dict(gridcolor="rgba(138,138,138,0.25)", zerolinecolor="rgba(138,138,138,0.45)"),
                         legend=dict(bgcolor="rgba(0,0,0,0)"),
                         hoverlabel=dict(bgcolor="#2b2b2b", font=dict(color="#efefef")))
    pio.templates["course"] = t
    pio.templates.default = "plotly_white+course"
    _register_renderer()
    return t


def _register_renderer():
    """Plotly's notebook renderers always inject MathJax 3.2.2 from a CDN, which collides with the MathJax 4 that
    Quarto loads for the book's equations. This renderer emits the same chart HTML without MathJax."""
    import plotly.io as pio
    from plotly.io._base_renderers import MimetypeRenderer

    class CourseRenderer(MimetypeRenderer):
        def to_mimebundle(self, fig_dict):
            html = pio.to_html(fig_dict, include_plotlyjs="cdn", include_mathjax=False, full_html=False,
                               config={"displaylogo": False, "responsive": True})
            return {"text/html": html}

    pio.renderers["course"] = CourseRenderer()
    pio.renderers.default = "course"
