"""Chỉ số dự báo và chỉ số danh mục."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 250


def ic_series(pred: pd.Series, y: pd.Series, method: str = "spearman") -> pd.Series:
    df = pd.concat({"p": pred, "y": y}, axis=1).dropna()
    return df.groupby(level="date").apply(lambda g: g["p"].corr(g["y"], method=method))


def ic_summary(
    ic: pd.Series, horizon: int = 5, lags: int | None = None, long_lags: int | None = None
) -> dict:
    """Tóm tắt IC theo ngày.

    - `icir`: chưa hiệu chỉnh cho chồng lấn của nhãn, chỉ để tham khảo.
    - `ic_tstat_nw`: Newey-West với `lags` (mặc định `horizon - 1`, mức tối thiểu cho nhãn
      chồng lấn `horizon` phiên).
    - `ic_tstat_nw_long`: Newey-West với `long_lags` (vd 21), kiểm tra độ vững khi IC còn tự
      tương quan sau `horizon` phiên; chỉ có khi truyền `long_lags`.
    - `ic_tstat_nonoverlap`: t-stat thường trên mẫu lấy mỗi `horizon` ngày.
    """
    clean = ic.dropna()
    nw_lags = horizon - 1 if lags is None else lags
    out = {
        "ic_mean": clean.mean(),
        "ic_std": clean.std(),
        "icir": clean.mean() / clean.std() * np.sqrt(TRADING_DAYS / 5),
        "ic_tstat_nw": ic_tstat_nw(clean, lags=nw_lags),
    }
    if long_lags is not None:
        out["ic_tstat_nw_long"] = ic_tstat_nw(clean, lags=long_lags)
    out["ic_tstat_nonoverlap"] = ic_tstat_nonoverlap(clean, step=horizon)
    out["ic_hit_rate"] = (clean > 0).mean()
    out["n_days"] = int(clean.count())
    return out


def ic_tstat_nonoverlap(ic: pd.Series, step: int, offset: int = 0) -> float:
    """T-stat thường trên mẫu không chồng lấn: lấy IC mỗi `step` ngày, bắt đầu từ `offset`.

    Với nhãn `step` phiên, các ngày cách nhau `step` không dùng chung lợi suất tương lai.
    Kết quả phụ thuộc `offset`; dùng như một kiểm tra độ vững, không thay Newey-West.
    """
    if step < 1:
        raise ValueError("step phải là số nguyên dương")
    if not 0 <= offset < step:
        raise ValueError("offset phải nằm trong [0, step)")
    values = pd.Series(ic, dtype=float).dropna().iloc[offset::step]
    n = len(values)
    if n < 2 or values.std(ddof=1) == 0:
        return float("nan")
    return float(values.mean() / (values.std(ddof=1) / np.sqrt(n)))


def ic_difference(ic_a: pd.Series, ic_b: pd.Series, lags: int) -> dict:
    """So sánh IC của hai mô hình trên các ngày chung: trung bình (a - b) và t-stat Newey-West.

    Kiểm định ghép cặp theo ngày, cùng tinh thần Diebold-Mariano với "loss" là -IC.
    """
    both = pd.concat({"a": ic_a, "b": ic_b}, axis=1).dropna()
    diff = both["a"] - both["b"]
    return {
        "ic_diff_mean": float(diff.mean()) if len(diff) else float("nan"),
        "ic_diff_tstat_nw": ic_tstat_nw(diff, lags=lags),
        "n_days_common": int(len(diff)),
    }


def ic_tstat_nw(ic: pd.Series, lags: int) -> float:
    """T-stat Newey-West với kernel Bartlett cho chuỗi IC theo ngày."""
    values = pd.Series(ic, dtype=float).dropna().to_numpy()
    n = len(values)
    if lags < 0:
        raise ValueError("lags phải không âm")
    if n < 2:
        return float("nan")

    centered = values - values.mean()
    long_run_var = np.var(values, ddof=1)
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1 - lag / (lags + 1)
        autocov = np.dot(centered[lag:], centered[:-lag]) / n
        long_run_var += 2 * weight * autocov

    variance_of_mean = long_run_var / n
    if variance_of_mean <= 0:
        return float("nan")
    return float(values.mean() / np.sqrt(variance_of_mean))


def quantile_spread(pred: pd.Series, y: pd.Series, q: int = 5) -> pd.Series:
    """Spread long-short gross mỗi ngày: nhóm dự báo cao nhất trừ thấp nhất."""
    if q < 1:
        raise ValueError("q phải là số nguyên dương")
    df = pd.concat({"pred": pred, "y": y}, axis=1).dropna()

    def spread(group: pd.DataFrame) -> float:
        ranks = group["pred"].rank(method="first")
        bins = np.floor((ranks - 1) * q / len(group)).astype(int)
        return float(group.loc[bins == q - 1, "y"].mean() - group.loc[bins == 0, "y"].mean())

    return df.groupby(level="date", sort=True).apply(spread).rename("quantile_spread")


def sharpe(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods)) if r.std() > 0 else 0.0


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def portfolio_summary(r: pd.Series, turnover: pd.Series | None = None) -> dict:
    ann = (1 + r).prod() ** (TRADING_DAYS / max(len(r), 1)) - 1
    out = {
        "ann_return": ann,
        "ann_vol": r.std() * np.sqrt(TRADING_DAYS),
        "sharpe": sharpe(r),
        "max_dd": max_drawdown(r),
    }
    if turnover is not None:
        out["avg_turnover"] = turnover.mean()
    return out


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def rolling_coverage(y: pd.Series, lo: pd.Series, hi: pd.Series, window: int = 63) -> pd.Series:
    hit = ((y >= lo) & (y <= hi)).astype(float).groupby(level="date").mean()
    return hit.rolling(window).mean()
