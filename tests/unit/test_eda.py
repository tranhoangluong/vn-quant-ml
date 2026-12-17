import numpy as np
import pandas as pd

from vnqml.data.eda import (
    cross_sectional_corr,
    index_regimes,
    limit_hit_rate_by_year,
    liquidity_by_year,
    membership_turnover,
    return_stats_by_year,
    ticker_data_quality,
    universe_coverage,
)


def _panel(rows):
    """Build a small panel from (date, ticker, return, basket, fill, tradable, ...)."""
    columns = [
        "date",
        "ticker",
        "ret",
        "in_universe",
        "is_fill",
        "tradable",
        "limit_up",
        "limit_down",
        "close",
        "volume",
        "bad_ohlc",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index(["date", "ticker"]).sort_index()


def test_universe_coverage_finds_days_with_fewer_than_30_observed_members():
    panel = _panel(
        [
            ("2024-01-02", "AAA", 0.01, True, False, True, False, False, 10, 5, False),
            ("2024-01-02", "BBB", 0.02, True, True, False, False, False, 10, 0, False),
            ("2024-01-02", "ZZZ", 0.03, False, False, True, False, False, 10, 5, False),
            ("2024-01-03", "AAA", 0.01, True, False, True, False, False, 10, 5, False),
            ("2024-01-03", "BBB", 0.02, True, True, True, False, False, 10, 0, False),
        ]
    )
    coverage = universe_coverage(panel)

    assert coverage["n_in_universe"].tolist() == [2, 2]
    assert coverage["n_observed"].tolist() == [1, 2]
    assert coverage["n_missing"].tolist() == [29, 28]


def test_return_stats_exclude_fills_and_rows_outside_the_basket():
    panel = _panel(
        [
            ("2024-01-02", "AAA", 0.01, True, False, True, False, False, 10, 10, False),
            ("2024-01-03", "AAA", 0.03, True, False, True, False, False, 10, 10, False),
            ("2024-01-04", "AAA", 0.90, True, True, False, False, False, 10, 0, False),
            ("2024-01-04", "ZZZ", 0.90, False, False, True, False, False, 10, 10, False),
        ]
    )
    stats = return_stats_by_year(panel).iloc[0]

    assert stats["n_observations"] == 2
    assert stats["mean"] == 0.02
    assert np.isclose(stats["std"], np.sqrt(0.0002))
    assert stats["q50"] == 0.02
    assert np.isclose(stats["std_annualized"], np.sqrt(0.0002 * 252))


def test_limit_hit_rates_use_only_real_in_basket_rows():
    panel = _panel(
        [
            ("2024-01-02", "AAA", 0.07, True, False, True, True, False, 10, 1, False),
            ("2024-01-03", "AAA", -0.07, True, False, True, False, True, 10, 1, False),
            ("2024-01-04", "AAA", 0.00, True, False, True, False, False, 10, 1, False),
            ("2024-01-04", "BBB", 0.07, True, True, False, True, False, 10, 0, False),
            ("2024-01-04", "ZZZ", 0.07, False, False, True, True, False, 10, 1, False),
        ]
    )
    rates = limit_hit_rate_by_year(panel).iloc[0]

    assert rates["n_sessions"] == 3
    assert rates["limit_up_count"] == rates["limit_down_count"] == 1
    assert rates["limit_up_rate"] == rates["limit_down_rate"] == 1 / 3


def test_liquidity_reports_median_vnd_turnover_and_zero_volume_rate():
    panel = _panel(
        [
            ("2024-01-02", "AAA", 0.01, True, False, True, False, False, 100, 2, False),
            ("2024-01-03", "AAA", 0.01, True, False, True, False, False, 100, 4, False),
            ("2024-01-04", "AAA", np.nan, True, True, False, False, False, 100, 0, False),
        ]
    )
    liquidity = liquidity_by_year(panel).iloc[0]

    assert liquidity["median_trading_value_vnd"] == 300
    assert liquidity["zero_volume_count"] == 1
    assert liquidity["zero_volume_rate"] == 1 / 3


def test_ticker_quality_counts_fills_and_real_price_dates():
    panel = _panel(
        [
            ("2024-01-02", "AAA", 0.01, True, False, True, False, False, 100, 2, False),
            ("2024-01-03", "AAA", np.nan, True, True, False, False, False, 100, 0, False),
            ("2024-01-04", "AAA", 0.02, True, False, False, False, False, 102, 2, True),
            ("2024-01-04", "ZZZ", 0.02, False, False, True, False, False, 102, 2, False),
        ]
    )
    quality = ticker_data_quality(panel).set_index("ticker").loc["AAA"]

    assert quality["in_universe_sessions"] == 3
    assert quality["fill_sessions"] == 1
    assert quality["nontradable_sessions"] == 2
    assert quality["bad_ohlc_sessions"] == 1
    assert quality["first_price_date"] == pd.Timestamp("2024-01-02")
    assert quality["last_price_date"] == pd.Timestamp("2024-01-04")


def test_membership_turnover_is_inferred_from_adjacent_snapshots():
    membership = pd.DataFrame(
        {
            "effective_date": ["2024-01-02", "2024-01-02", "2024-07-02", "2024-07-02"],
            "ticker": ["AAA", "BBB", "BBB", "CCC"],
        }
    )
    turnover = membership_turnover(membership)

    assert pd.isna(turnover.loc[0, "n_added"])
    assert turnover.loc[1, "n_added"] == 1
    assert turnover.loc[1, "added"] == "CCC"
    assert turnover.loc[1, "n_removed"] == 1
    assert turnover.loc[1, "removed"] == "AAA"


def test_cross_sectional_corr_is_one_for_identical_monthly_return_series():
    rows = []
    returns = np.linspace(-0.02, 0.03, 20)
    for day, value in zip(pd.date_range("2024-01-02", periods=20, freq="B"), returns):
        for ticker in ("AAA", "BBB"):
            rows.append((day, ticker, value, True, False, True, False, False, 100, 10, False))
    corr = cross_sectional_corr(_panel(rows), min_observations=20)

    assert len(corr) == 1
    assert corr.loc[0, "n_tickers"] == 2
    assert corr.loc[0, "n_pairs"] == 1
    assert corr.loc[0, "mean_pairwise_corr"] == 1.0


def test_index_regimes_drawdown_is_zero_at_peak_and_negative_after_peak():
    dates = pd.date_range("2024-01-02", periods=65, freq="B")
    close = pd.Series([100.0] * 63 + [120.0, 90.0], index=dates)
    regimes = index_regimes(close)

    assert regimes.loc[63, "drawdown"] == 0.0
    assert regimes.loc[64, "drawdown"] == -0.25
    assert regimes.loc[64, "vol_63_annualized"] > 0
