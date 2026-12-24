import numpy as np

from vnqml.labels.forward_returns import make_label


def test_rank_label_has_zero_daily_cross_sectional_mean(panel, cfg):
    cfg["label"]["type"] = "rank"
    y = make_label(panel, cfg)
    daily_mean = y.groupby(level="date").mean().dropna()
    assert np.allclose(daily_mean, 0.0)
