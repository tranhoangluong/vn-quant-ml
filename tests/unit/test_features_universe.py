import numpy as np
import pandas as pd

from vnqml.features.build import build_features
from vnqml.labels.forward_returns import forward_return, make_label


def test_out_of_universe_extreme_ticker_does_not_change_features_or_labels(panel, cfg):
    members = panel.copy()
    members["in_universe"] = True
    dates = members.index.get_level_values("date").unique()
    outside = members.xs("T00", level="ticker").copy()
    outside.index = pd.MultiIndex.from_arrays(
        [dates, np.repeat("OUT", len(dates))], names=members.index.names
    )
    outside["open"] = 1e9
    outside["high"] = 2e9
    outside["low"] = 5e8
    outside["close"] = np.linspace(1e9, 2e9, len(dates))
    outside["volume"] = 1e15
    outside["ret"] = 0.5
    outside["in_universe"] = False
    augmented = pd.concat([members, outside]).sort_index()

    expected_X = build_features(members, cfg)
    actual_X = build_features(augmented, cfg)
    expected_y = make_label(members, cfg)
    actual_y = make_label(augmented, cfg)

    pd.testing.assert_frame_equal(actual_X, expected_X)
    pd.testing.assert_series_equal(actual_y, expected_y)


def test_cross_sectional_ranks_are_centered_inside_universe(panel, cfg):
    members = panel.copy()
    members["in_universe"] = True
    X = build_features(members, cfg)

    for _, daily in X.groupby(level="date"):
        for column in X.columns:
            values = daily[column].dropna()
            if values.empty:
                continue
            assert values.min() >= -0.5
            assert values.max() <= 0.5
            assert np.isclose(values.mean(), 0.0, atol=1e-12)


def test_excess_return_is_centered_inside_universe(panel, cfg):
    members = panel.copy()
    members["in_universe"] = True
    y = make_label(members, cfg)
    daily_means = y.groupby(level="date").mean().dropna()
    np.testing.assert_allclose(daily_means.to_numpy(), 0.0, atol=1e-12)


def test_label_remains_when_ticker_leaves_after_label_date(panel, cfg):
    members = panel.copy()
    members["in_universe"] = True
    cfg["label"]["type"] = "raw_return"
    ticker = "T00"
    ticker_dates = members.xs(ticker, level="ticker").index
    i = 100
    date = ticker_dates[i]
    members.loc[(ticker_dates[i + 2 :], ticker), "in_universe"] = False

    y = make_label(members, cfg)
    expected = forward_return(panel, cfg["label"]["horizon"], "next_close").loc[(date, ticker)]

    assert (date, ticker) in y.index
    assert np.isclose(y.loc[(date, ticker)], expected)
