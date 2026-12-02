"""Small figure helpers for the hands-on labs (chapters 41-63): every lab ends by showing the reader what its code
computed, and every lab that trains a model shows the loss curve and the trained model's output.

    from behavior_course.viz import lab
    lab.training_curve({"conditioned": losses}).show()
    lab.lines(range(30), {"demonstration": y, "policy sample": y_hat}, "action step", "arm target (rad)").show()

All figures use the book's template and the validated colour order (behavior_course.viz.SERIES, fixed, never
cycled), one y-axis, a legend for two or more series and hover labels. Each function returns a plotly Figure, so a
lab can add annotations before showing it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from behavior_course.viz import SERIES, plotly_template

DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")


def _layout(fig, xaxis: str, yaxis: str, title: str | None, height: int, n_series: int):
    # legend below the plot: above it, it collides with the title and with Plotly's toolbar (top right)
    legend = n_series > 1
    fig.update_layout(height=height + (40 if legend else 0), xaxis_title=xaxis, yaxis_title=yaxis, showlegend=legend,
                      title=dict(text=title, x=0, font=dict(size=14)) if title else None,
                      margin=dict(l=10, r=10, t=50 if title else 30, b=90 if legend else 40),
                      legend=dict(orientation="h", yanchor="top", y=-0.22 if xaxis else -0.12, x=0))
    return fig


def _colour(i: int) -> str:
    if i >= len(SERIES):
        raise ValueError(f"{i + 1} series: fold extras into small multiples rather than cycling colours")
    return SERIES[i]


def training_curve(curves: Mapping[str, Sequence[float]], smooth: int = 0, log_y: bool = False,
                   xaxis: str = "training step", yaxis: str = "loss", title: str | None = None, height: int = 320):
    """Loss against step for one or more runs. smooth > 1 draws a moving average over the raw curve (kept faint)."""
    import plotly.graph_objects as go
    plotly_template()
    fig = go.Figure()
    for i, (name, ys) in enumerate(curves.items()):
        ys = np.asarray(ys, dtype=float)
        x = np.arange(1, len(ys) + 1)
        if smooth > 1:
            fig.add_trace(go.Scatter(x=x, y=ys, mode="lines", line=dict(color=_colour(i), width=1), opacity=0.3,
                                     showlegend=False, hoverinfo="skip"))
            ys = np.convolve(ys, np.ones(smooth) / smooth, mode="valid")
            x = x[smooth - 1:]
        fig.add_trace(go.Scatter(x=x, y=ys, mode="lines", name=name, line=dict(color=_colour(i), width=2),
                                 hovertemplate=f"{name}<br>step %{{x}}: %{{y:.4g}}<extra></extra>"))
    if log_y:
        fig.update_yaxes(type="log")
    return _layout(fig, xaxis, yaxis + (f" ({smooth}-step average)" if smooth > 1 else ""), title, height, len(curves))


def lines(x, curves: Mapping[str, Sequence[float]], xaxis: str, yaxis: str, title: str | None = None,
          markers: bool = False, step: bool = False, dashed: Sequence[str] = (), height: int = 320):
    """Several series over a shared x. Names in `dashed` are drawn dashed (e.g. a target next to a prediction)."""
    import plotly.graph_objects as go
    plotly_template()
    fig = go.Figure()
    for i, (name, ys) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(
            x=list(x), y=np.asarray(ys, dtype=float), name=name, mode="lines+markers" if markers else "lines",
            line=dict(color=_colour(i), width=2, dash="dash" if name in dashed else "solid",
                      shape="hv" if step else "linear"),
            marker=dict(size=8), hovertemplate=f"{name}<br>{xaxis} %{{x}}: %{{y:.4g}}<extra></extra>"))
    return _layout(fig, xaxis, yaxis, title, height, len(curves))


def bars(categories: Sequence, groups: Mapping[str, Sequence[float]], yaxis: str, xaxis: str = "",
         title: str | None = None, text: bool = True, height: int = 320):
    """Grouped bars: one group of bars per category, one colour per series."""
    import plotly.graph_objects as go
    plotly_template()
    fig = go.Figure()
    cats = [str(c) for c in categories]
    for i, (name, ys) in enumerate(groups.items()):
        ys = np.asarray(ys, dtype=float)
        fig.add_trace(go.Bar(x=cats, y=ys, name=name, marker_color=_colour(i),
                             text=[f"{v:.3g}" for v in ys] if text else None, textposition="outside",
                             hovertemplate=f"{name}<br>%{{x}}: %{{y:.4g}}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    return _layout(fig, xaxis, yaxis, title, height, len(groups))


def heatmap(z, x: Sequence, y: Sequence, zlabel: str, xaxis: str = "", yaxis: str = "", title: str | None = None,
            diverging: bool = False, annotate: bool = False, height: int = 320, zmid: float = 0.0):
    """A matrix as a heatmap: sequential (one hue) for magnitudes, diverging around zmid for signed values."""
    import plotly.graph_objects as go

    from behavior_course.viz import DIVERGING, THEMES
    plotly_template()
    z = np.asarray(z, dtype=float)
    if diverging:
        scale, extra = [[0, DIVERGING[0]], [0.5, "#bdbdbd"], [1, DIVERGING[2]]], dict(zmid=zmid)
    else:
        seq = THEMES["light"]["seq"]
        scale, extra = [[i / (len(seq) - 1), c] for i, c in enumerate(seq)], {}
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(v) for v in x], y=[str(v) for v in y], colorscale=scale, colorbar=dict(title=zlabel),
        text=np.vectorize(lambda v: f"{v:.2g}")(z) if annotate else None, texttemplate="%{text}" if annotate else None,
        hovertemplate=f"{yaxis or 'row'} %{{y}}, {xaxis or 'column'} %{{x}}<br>{zlabel}: %{{z:.4g}}<extra></extra>",
        xgap=2, ygap=2, **extra))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, xaxis, yaxis, title, height, 1)


def paired(names: Sequence[str], before: Sequence[float], after: Sequence[float], labels: tuple[str, str],
           yaxis: str, title: str | None = None, height: int = 320):
    """Paired values (same seed, episode or instance) as slope lines from `before` to `after`."""
    import plotly.graph_objects as go
    plotly_template()
    fig = go.Figure()
    for j, name in enumerate(names):
        fig.add_trace(go.Scatter(x=list(labels), y=[before[j], after[j]], mode="lines+markers", name=str(name),
                                 line=dict(color=_colour(j), width=2), marker=dict(size=9),
                                 hovertemplate=f"{name}<br>%{{x}}: %{{y:.4g}}<extra></extra>"))
    return _layout(fig, "", yaxis, title, height, len(names))
