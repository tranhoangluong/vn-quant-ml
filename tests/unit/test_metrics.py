import numpy as np
import pandas as pd

from vnqml.evaluation.metrics import (
    ic_difference,
    ic_summary,
    ic_tstat_nonoverlap,
    ic_tstat_nw,
    quantile_spread,
)


def test_ic_tstat_nw_with_zero_lags_matches_classic_t_statistic():
    ic = pd.Series([1.0, 2.0, 3.0])
    expected = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
    assert np.isclose(ic_tstat_nw(ic, lags=0), expected)


def test_ic_tstat_nw_reduces_t_stat_for_positive_autocorrelation():
    ic = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    classic = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
    assert ic_tstat_nw(ic, lags=2) < classic


def test_ic_summary_reports_overlap_aware_statistics():
    summary = ic_summary(pd.Series([0.1, -0.1, 0.2]), horizon=3)
    assert summary["n_days"] == 3
    assert np.isclose(summary["ic_hit_rate"], 2 / 3)
    assert "ic_tstat_nw" in summary


def test_quantile_spread_on_ten_tickers():
    dates = pd.date_range("2020-01-01", periods=1)
    index = pd.MultiIndex.from_product(
        [dates, [f"T{i}" for i in range(10)]], names=["date", "ticker"]
    )
    pred = pd.Series(np.arange(1.0, 11.0), index=index)
    y = pd.Series(np.arange(1.0, 11.0), index=index)
    spread = quantile_spread(pred, y, q=5)
    assert np.isclose(spread.iloc[0], 8.0)


def test_ic_tstat_nonoverlap_uses_every_step_th_value():
    ic = pd.Series([1.0, 9.0, 2.0, 9.0, 3.0, 9.0])
    sample = pd.Series([1.0, 2.0, 3.0])
    expected = sample.mean() / (sample.std(ddof=1) / np.sqrt(3))
    assert np.isclose(ic_tstat_nonoverlap(ic, step=2), expected)
    assert np.isnan(ic_tstat_nonoverlap(ic, step=2, offset=1))  # toàn 9.0, std = 0


def test_ic_summary_adds_long_lag_and_nonoverlap_statistics():
    ic = pd.Series(np.sin(np.arange(200) / 7.0) + 0.3)
    summary = ic_summary(ic, horizon=5, long_lags=21)
    assert np.isclose(summary["ic_tstat_nw_long"], ic_tstat_nw(ic, lags=21))
    assert np.isclose(summary["ic_tstat_nonoverlap"], ic_tstat_nonoverlap(ic, step=5))
    assert "ic_tstat_nw_long" not in ic_summary(ic, horizon=5)


def test_ic_difference_is_paired_on_common_dates():
    dates = pd.date_range("2020-01-01", periods=5)
    a = pd.Series([0.3, 0.1, 0.4, 0.2, 0.5], index=dates)
    b = pd.Series([0.1, 0.0, 0.2, np.nan, 0.3], index=dates)
    out = ic_difference(a, b, lags=0)
    diff = pd.Series([0.2, 0.1, 0.2, 0.2])
    assert out["n_days_common"] == 4
    assert np.isclose(out["ic_diff_mean"], diff.mean())
    assert np.isclose(out["ic_diff_tstat_nw"], ic_tstat_nw(diff, lags=0))
