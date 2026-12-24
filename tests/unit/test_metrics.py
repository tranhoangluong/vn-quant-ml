import numpy as np
import pandas as pd

from vnqml.evaluation.metrics import ic_summary, ic_tstat_nw, quantile_spread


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
