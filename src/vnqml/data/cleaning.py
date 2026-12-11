"""Làm sạch giá: điều chỉnh, loại phiên lỗi, đánh dấu phiên chạm trần/sàn."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_listing_overrides(path: str | Path | None) -> pd.Series | None:
    """Đọc ngày bắt đầu lịch sử hợp lệ cho các mã bị dùng lại."""
    if path is None:
        return None

    # File sửa tay: chấp nhận "VHM, 2018-05-17" (dấu cách sau dấu phẩy).
    overrides = pd.read_csv(path, comment="#", skipinitialspace=True)
    if "ticker" not in overrides or "start_date" not in overrides:
        raise ValueError("listing overrides phải có các cột 'ticker' và 'start_date'")

    duplicate_tickers = overrides.loc[
        overrides["ticker"].duplicated(keep=False), "ticker"
    ].drop_duplicates()
    if not duplicate_tickers.empty:
        tickers = duplicate_tickers.astype(str).str.cat(sep=", ")
        raise ValueError(f"ticker trùng trong listing overrides: {tickers}")

    start_dates = pd.to_datetime(overrides["start_date"], errors="coerce")
    invalid_dates = start_dates.isna()
    if invalid_dates.any():
        tickers = overrides.loc[invalid_dates, "ticker"].astype(str).str.cat(sep=", ")
        raise ValueError(f"start_date không hợp lệ trong listing overrides: {tickers}")

    result = pd.Series(
        start_dates.to_numpy(),
        index=pd.Index(overrides["ticker"], name="ticker"),
        name="start_date",
    )
    return result


def basic_clean(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p = p[~p.index.duplicated(keep="last")]
    p = p[(p["close"] > 0) & (p["volume"] >= 0)]
    return p.sort_index()


def add_returns(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    g = p.groupby(level="ticker")
    p["ret"] = g["close"].pct_change()
    p["prev_close"] = g["close"].shift(1)
    return p


def flag_price_limits(panel: pd.DataFrame, limit: float | None, tol: float = 0.002) -> pd.DataFrame:
    """limit_up/limit_down: phiên đóng cửa sát trần/sàn → khó mua/bán thực tế.

    Ghi chú: tick size làm giá trần thực tế thấp hơn prev_close*(1+limit) một chút,
    nên dùng sai số `tol`.
    """
    p = panel.copy()
    if limit is None:
        p["limit_up"] = False
        p["limit_down"] = False
        return p
    r = p["close"] / p["prev_close"] - 1
    p["limit_up"] = (r >= limit - tol).fillna(False)
    p["limit_down"] = (r <= -limit + tol).fillna(False)
    return p


def winsorize_cs(s: pd.Series, q: float = 0.01) -> pd.Series:
    """Cắt đuôi theo tiết diện từng ngày."""

    def _w(x: pd.Series) -> pd.Series:
        lo, hi = np.nanquantile(x, [q, 1 - q]) if x.notna().any() else (np.nan, np.nan)
        return x.clip(lo, hi)

    return s.groupby(level="date", group_keys=False).apply(_w)


def trading_calendar(index_prices: pd.DataFrame, symbol: str = "VNINDEX") -> pd.DatetimeIndex:
    """Lấy lịch giao dịch từ các phiên có khối lượng dương của mã chỉ số.

    Chấp nhận bảng long có ``date`` và ``ticker`` ở cột hoặc ở index. Nếu mã chỉ số
    không xuất hiện trong dữ liệu, hàm báo lỗi và nêu tên mã.
    """
    prices = index_prices.copy()
    if "date" not in prices.columns or "ticker" not in prices.columns:
        prices = prices.reset_index()

    symbol_rows = prices.loc[prices["ticker"] == symbol]
    if symbol_rows.empty:
        raise ValueError(f"Không tìm thấy mã {symbol} trong dữ liệu chỉ số")

    dates = pd.DatetimeIndex(symbol_rows.loc[symbol_rows["volume"] > 0, "date"].dropna())
    return dates.unique().sort_values().rename("date")


def clean_vci_prices(
    panel: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    listing_start: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Làm sạch panel giá VCI theo lịch giao dịch và gắn cờ phiên không thể giao dịch.

    Thứ tự xử lý: (1) bỏ ngày ngoài lịch; (1b) áp dụng ngày bắt đầu thủ công cho mã
    bị dùng lại để tránh nối lịch sử của hai công ty khác nhau; (2) giữ dòng trùng cuối
    cùng rồi bỏ close thiếu hoặc không dương; (3–4) đánh dấu OHLC sai và phiên fill
    trước khi đặt open, high, low sai thành NaN; (5) bỏ dữ liệu trước phiên giao dịch
    đầu tiên của từng mã; (6) tính cờ tradable. Không cắt phần đuôi lịch sử vì tại
    thời điểm hiện tại ta không thể biết mã sẽ bị hủy niêm yết trong tương lai.
    """
    out = panel.copy()
    rows_in = len(out)

    dates = pd.DatetimeIndex(out.index.get_level_values("date")).as_unit("ns")
    calendar_dates = pd.DatetimeIndex(calendar).as_unit("ns")
    in_calendar = dates.isin(calendar_dates)
    dropped_not_in_calendar = int((~in_calendar).sum())
    out = out.iloc[in_calendar].copy()

    if listing_start is None:
        dropped_listing_override = 0
    else:
        tickers = out.index.get_level_values("ticker")
        start = pd.Series(tickers, index=out.index).map(listing_start)
        start_dates = pd.DatetimeIndex(start).as_unit("ns")
        keep_after_override = start_dates.isna() | (dates[in_calendar] >= start_dates)
        dropped_listing_override = int((~keep_after_override).sum())
        out = out.iloc[keep_after_override].copy()

    duplicate = out.index.duplicated(keep="last")
    dropped_duplicate = int(duplicate.sum())
    out = out.iloc[~duplicate].copy()

    valid_close = out["close"].notna() & (out["close"] > 0)
    dropped_bad_close = int((~valid_close).sum())
    out = out.loc[valid_close].copy()

    open_price, high, low, close = out["open"], out["high"], out["low"], out["close"]
    volume = out["volume"]
    is_fill = (volume == 0) & (open_price == high) & (high == low) & (low == close)
    bad_ohlc = (
        out[["open", "high", "low"]].isna().any(axis=1)
        | (out[["open", "high", "low"]] <= 0).any(axis=1)
        | (high < pd.concat([open_price, close], axis=1).max(axis=1))
        | (low > pd.concat([open_price, close], axis=1).min(axis=1))
    )
    bad_ohlc = bad_ohlc.astype(bool)
    is_fill = is_fill.astype(bool)
    flagged_bad_ohlc = int(bad_ohlc.sum())
    flagged_is_fill = int(is_fill.sum())

    out["bad_ohlc"] = bad_ohlc
    out["is_fill"] = is_fill
    out.loc[bad_ohlc, ["open", "high", "low"]] = np.nan

    dates = pd.DatetimeIndex(out.index.get_level_values("date")).as_unit("ns")
    tickers = out.index.get_level_values("ticker")
    date_by_ticker = pd.Series(dates, index=out.index)
    traded = out["volume"] > 0
    first = date_by_ticker.loc[traded].groupby(level="ticker").min()
    ticker_by_row = pd.Series(tickers.to_numpy(), index=out.index)
    start = pd.to_datetime(ticker_by_row.map(first.to_dict()))
    keep_after_listing = dates >= pd.DatetimeIndex(start).as_unit("ns")

    dropped_pre_listing = int((~keep_after_listing).sum())
    tickers_never_traded = int(tickers[~tickers.isin(first.index)].nunique())
    dropped_tickers = tickers[~keep_after_listing].unique()
    remaining_tickers = tickers[keep_after_listing].unique()
    tickers_trimmed = int(pd.Index(dropped_tickers).isin(remaining_tickers).sum())
    out = out.iloc[keep_after_listing].copy()

    out["tradable"] = (~out["is_fill"] & ~out["bad_ohlc"] & (out["volume"] > 0)).astype(bool)
    out = out.sort_index()

    stats = {
        "rows_in": int(rows_in),
        "dropped_not_in_calendar": dropped_not_in_calendar,
        "dropped_listing_override": dropped_listing_override,
        "dropped_duplicate": dropped_duplicate,
        "dropped_bad_close": dropped_bad_close,
        "flagged_bad_ohlc": flagged_bad_ohlc,
        "flagged_is_fill": flagged_is_fill,
        "dropped_pre_listing": dropped_pre_listing,
        "tickers_trimmed": tickers_trimmed,
        "tickers_never_traded": tickers_never_traded,
        "rows_out": int(len(out)),
        "rows_tradable": int(out["tradable"].sum()),
    }
    return out, stats
