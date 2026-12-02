import numpy as np
import pytest

from behavior_course.viz import SERIES, lab


def test_training_curve_smooths_and_keeps_raw():
    fig = lab.training_curve({"run": np.linspace(2, 1, 50)}, smooth=10)
    raw, smooth = fig.data
    assert len(raw.y) == 50 and len(smooth.y) == 41
    assert raw.line.color == smooth.line.color == SERIES[0]
    assert fig.layout.showlegend is False  # one series: the title names it, no legend box


def test_colours_follow_fixed_order_and_legend_for_two():
    fig = lab.lines(range(3), {"a": [1, 2, 3], "b": [3, 2, 1]}, "x", "y", dashed=["b"])
    assert [t.line.color for t in fig.data] == SERIES[:2]
    assert fig.data[1].line.dash == "dash" and fig.layout.showlegend is True
    assert all(t.hovertemplate for t in fig.data)


def test_too_many_series_is_refused_not_cycled():
    with pytest.raises(ValueError):
        lab.bars(["x"], {str(i): [i] for i in range(len(SERIES) + 1)}, "y")


def test_heatmap_and_paired():
    fig = lab.heatmap(np.eye(3) - 0.5, range(3), range(3), "value", diverging=True, annotate=True)
    assert fig.data[0].zmid == 0
    fig = lab.paired(["s1", "s2"], [1, 2], [2, 1], ("before", "after"), "metric")
    assert [list(t.y) for t in fig.data] == [[1, 2], [2, 1]]
