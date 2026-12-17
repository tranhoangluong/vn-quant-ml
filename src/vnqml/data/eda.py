"""Các hàm thuần để tổng hợp khám phá dữ liệu panel VN30 và chỉ số.

Giá ngày của VCI tính bằng VND (đồng), khối lượng tính bằng cổ phiếu. Vì vậy,
``close * volume`` là giá trị giao dịch bằng VND. Đơn vị này theo quy ước nguồn VCI
trong :mod:`vnqml.data.sources` và siêu dữ liệu của snapshot đã tải.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _in_universe(panel: pd.DataFrame) -> pd.Series:
    """Trả về mặt nạ cho các dòng thuộc rổ tại thời điểm đó, kể cả dòng được điền."""
    return panel["in_universe"].fillna(False).astype(bool)


def _real_basket(panel: pd.DataFrame) -> pd.Series:
    """Trả về mặt nạ cho các dòng giá thật trong rổ tại thời điểm đó."""
    return _in_universe(panel) & ~panel["is_fill"].fillna(False).astype(bool)


def _date_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Đặt các mức ngày và mã cổ phiếu của MultiIndex thành cột."""
    if not isinstance(panel.index, pd.MultiIndex) or not {"date", "ticker"}.issubset(
        panel.index.names
    ):
        raise ValueError("index của panel phải là MultiIndex tên ('date', 'ticker')")
    return panel.reset_index()


def universe_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """Đếm số mã trong rổ và số mã có dữ liệu quan sát được theo từng ngày.

    ``n_observed`` đếm mã trong rổ có dòng giá thật hoặc được đánh dấu có thể giao
    dịch. Với ngày đã có rổ, ``n_observed < 30`` cho biết ngày đó có dưới 30 mã
    quan sát được. Các ngày trước kỳ snapshot đầu tiên không được đánh dấu thiếu.
    """
    frame = _date_frame(panel)
    in_basket = _in_universe(panel).to_numpy()
    real = ~panel["is_fill"].fillna(False).astype(bool).to_numpy()
    tradable = panel["tradable"].fillna(False).astype(bool).to_numpy()
    frame["_basket_ticker"] = frame["ticker"].where(in_basket)
    frame["_observed_ticker"] = frame["ticker"].where(in_basket & (real | tradable))
    out = (
        frame.groupby("date", sort=True)
        .agg(
            n_in_universe=("_basket_ticker", "nunique"),
            n_observed=("_observed_ticker", "nunique"),
        )
        .reset_index()
    )
    has_universe = out["n_in_universe"] > 0
    out["n_missing"] = (30 - out["n_observed"]).clip(lower=0).where(has_universe)
    out["is_incomplete"] = has_universe & (out["n_observed"] < 30)
    return out


def return_stats_by_year(panel: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp lợi suất ngày theo năm, chỉ tính dòng giá thật trong rổ."""
    frame = _date_frame(panel.loc[_real_basket(panel), ["ret"]])
    frame = frame.loc[frame["ret"].notna()].copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "n_observations",
                "mean",
                "std",
                "skew",
                "kurtosis",
                "q01",
                "q05",
                "q50",
                "q95",
                "q99",
                "std_annualized",
            ]
        )

    frame["year"] = frame["date"].dt.year
    rows = []
    for year, group in frame.groupby("year", sort=True):
        returns = group["ret"]
        std = returns.std()
        rows.append(
            {
                "year": year,
                "n_observations": int(returns.count()),
                "mean": returns.mean(),
                "std": std,
                "skew": returns.skew(),
                "kurtosis": returns.kurtosis(),
                "q01": returns.quantile(0.01),
                "q05": returns.quantile(0.05),
                "q50": returns.quantile(0.50),
                "q95": returns.quantile(0.95),
                "q99": returns.quantile(0.99),
                "std_annualized": std * np.sqrt(252),
            }
        )
    return pd.DataFrame(rows)


def limit_hit_rate_by_year(panel: pd.DataFrame) -> pd.DataFrame:
    """Đếm và tính tỷ lệ chạm trần/sàn hằng năm trên dòng giá thật trong rổ."""
    frame = _date_frame(panel.loc[_real_basket(panel), ["limit_up", "limit_down"]])
    frame["year"] = frame["date"].dt.year
    rows = []
    for year, group in frame.groupby("year", sort=True):
        n = len(group)
        up = group["limit_up"].fillna(False).astype(bool)
        down = group["limit_down"].fillna(False).astype(bool)
        rows.append(
            {
                "year": year,
                "n_sessions": n,
                "limit_up_count": int(up.sum()),
                "limit_up_rate": up.mean() if n else np.nan,
                "limit_down_count": int(down.sum()),
                "limit_down_rate": down.mean() if n else np.nan,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "year",
            "n_sessions",
            "limit_up_count",
            "limit_up_rate",
            "limit_down_count",
            "limit_down_rate",
        ],
    )


def liquidity_by_year(panel: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp giá trị giao dịch và tỷ lệ phiên khối lượng bằng 0 theo năm.

    ``close`` của VCI tính bằng VND/cổ phiếu, ``volume`` tính bằng cổ phiếu, nên
    giá trị giao dịch ``close * volume`` tính bằng VND. Trung vị năm được tính trên
    các mã-ngày có giá thật trong rổ. Tỷ lệ khối lượng bằng 0 dùng mọi dòng trong
    rổ, kể cả dòng được điền, để các phiên điền số 0 vẫn được tính vào tỷ lệ.
    """
    all_basket = _date_frame(panel.loc[_in_universe(panel), ["close", "volume", "is_fill"]])
    all_basket["year"] = all_basket["date"].dt.year
    all_basket["trading_value"] = all_basket["close"] * all_basket["volume"]
    all_basket["zero_volume"] = all_basket["volume"].eq(0)

    real = all_basket.loc[~all_basket["is_fill"].fillna(False).astype(bool)]
    value_median = real.groupby("year", sort=True)["trading_value"].median()
    rows = []
    for year, group in all_basket.groupby("year", sort=True):
        rows.append(
            {
                "year": year,
                "median_trading_value_vnd": value_median.get(year, np.nan),
                "n_in_universe_sessions": len(group),
                "zero_volume_count": int(group["zero_volume"].sum()),
                "zero_volume_rate": group["zero_volume"].mean(),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "year",
            "median_trading_value_vnd",
            "n_in_universe_sessions",
            "zero_volume_count",
            "zero_volume_rate",
        ],
    )


def ticker_data_quality(panel: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp số phiên trong rổ và độ bao phủ giá thật cho từng mã."""
    frame = _date_frame(
        panel.loc[_in_universe(panel), ["is_fill", "tradable", "bad_ohlc", "close"]]
    )
    columns = [
        "ticker",
        "in_universe_sessions",
        "fill_sessions",
        "nontradable_sessions",
        "bad_ohlc_sessions",
        "first_price_date",
        "last_price_date",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    frame["is_fill"] = frame["is_fill"].fillna(False).astype(bool)
    frame["tradable"] = frame["tradable"].fillna(False).astype(bool)
    frame["bad_ohlc"] = frame["bad_ohlc"].fillna(False).astype(bool)
    rows = []
    for ticker, group in frame.groupby("ticker", sort=True):
        price_dates = group.loc[~group["is_fill"] & group["close"].notna(), "date"]
        rows.append(
            {
                "ticker": ticker,
                "in_universe_sessions": len(group),
                "fill_sessions": int(group["is_fill"].sum()),
                "nontradable_sessions": int((~group["tradable"]).sum()),
                "bad_ohlc_sessions": int(group["bad_ohlc"].sum()),
                "first_price_date": price_dates.min() if not price_dates.empty else pd.NaT,
                "last_price_date": price_dates.max() if not price_dates.empty else pd.NaT,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def membership_turnover(membership: pd.DataFrame) -> pd.DataFrame:
    """Suy ra mã thêm/bớt bằng cách so sánh các snapshot rổ liên tiếp.

    Snapshot đầu tiên làm mốc so sánh nên số mã thêm/bớt của kỳ đó chưa xác định
    (NaN).
    """
    required = {"effective_date", "ticker"}
    if not required.issubset(membership.columns):
        raise ValueError("membership phải có các cột 'effective_date' và 'ticker'")
    snapshots = membership.copy()
    snapshots["effective_date"] = pd.to_datetime(snapshots["effective_date"])
    baskets = [
        (date, set(group["ticker"].dropna().astype(str)))
        for date, group in snapshots.groupby("effective_date", sort=True)
    ]
    rows = []
    previous: set[str] | None = None
    for date, current in baskets:
        if previous is None:
            added: set[str] = set()
            removed: set[str] = set()
            n_added = np.nan
            n_removed = np.nan
        else:
            added = current - previous
            removed = previous - current
            n_added = len(added)
            n_removed = len(removed)
        rows.append(
            {
                "effective_date": date,
                "n_added": n_added,
                "added": " ".join(sorted(added)),
                "n_removed": n_removed,
                "removed": " ".join(sorted(removed)),
            }
        )
        previous = current
    return pd.DataFrame(
        rows, columns=["effective_date", "n_added", "added", "n_removed", "removed"]
    )


def cross_sectional_corr(
    panel: pd.DataFrame, freq: str = "ME", min_observations: int = 10
) -> pd.DataFrame:
    """Tính tương quan lợi suất từng cặp trung bình theo kỳ cho các mã đủ dữ liệu.

    Chỉ đưa mã vào kỳ nếu mã có ít nhất ``min_observations`` lợi suất ngày khác
    null trên các dòng giá thật trong rổ ở kỳ đó.
    """
    if min_observations < 1:
        raise ValueError("min_observations phải lớn hơn hoặc bằng 1")
    selected = panel.loc[_real_basket(panel), ["ret"]].dropna(subset=["ret"]).reset_index()
    columns = ["period", "mean_pairwise_corr", "n_tickers", "n_pairs"]
    if selected.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for period, group in selected.groupby(pd.Grouper(key="date", freq=freq), sort=True):
        wide = group.pivot(index="date", columns="ticker", values="ret")
        wide = wide.loc[:, wide.count() >= min_observations]
        corr = wide.corr(min_periods=min_observations)
        values = corr.to_numpy(dtype=float)
        upper = values[np.triu_indices_from(values, k=1)]
        valid = upper[np.isfinite(upper)]
        rows.append(
            {
                "period": period,
                "mean_pairwise_corr": float(valid.mean()) if len(valid) else np.nan,
                "n_tickers": wide.shape[1],
                "n_pairs": len(valid),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def index_regimes(index_close: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Tính mức sụt giảm từ đỉnh và biến động năm hóa 63 phiên của chỉ số VN30."""
    if isinstance(index_close, pd.DataFrame):
        if "close" not in index_close:
            raise ValueError("DataFrame index_close phải có cột 'close'")
        close = index_close["close"]
    else:
        close = index_close
    close = pd.to_numeric(close, errors="coerce").dropna().sort_index()
    drawdown = close / close.cummax() - 1
    daily_return = close.pct_change()
    volatility = daily_return.rolling(63, min_periods=63).std() * np.sqrt(252)
    return pd.DataFrame(
        {
            "date": close.index,
            "close": close.to_numpy(),
            "drawdown": drawdown.to_numpy(),
            "vol_63_annualized": volatility.to_numpy(),
        }
    )
