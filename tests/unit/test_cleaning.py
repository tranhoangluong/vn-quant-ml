import numpy as np
import pandas as pd
import pytest

from vnqml.data.cleaning import clean_vci_prices, trading_calendar


def _panel(rows, date_unit="ns"):
    frame = pd.DataFrame(rows, columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    dates = pd.DatetimeIndex(frame.pop("date")).as_unit(date_unit)
    tickers = frame.pop("ticker")
    frame.index = pd.MultiIndex.from_arrays([dates, tickers], names=["date", "ticker"])
    return frame


def _row(date, ticker="AAA", open_=10.0, high=11.0, low=9.0, close=10.0, volume=100.0):
    return [date, ticker, open_, high, low, close, volume]


def test_trading_calendar_uses_positive_volume_for_requested_symbol():
    source = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-02", "2024-01-01"]),
            "ticker": ["VNINDEX", "VNINDEX", "VN30", "VNINDEX"],
            "volume": [1, 0, 100, 10],
        }
    )

    result = trading_calendar(source)

    assert result.name == "date"
    assert result.tolist() == list(pd.to_datetime(["2024-01-01", "2024-01-03"]))
    indexed_result = trading_calendar(source.set_index(["date", "ticker"]))
    pd.testing.assert_index_equal(indexed_result, result)


def test_trading_calendar_raises_when_symbol_is_absent():
    source = pd.DataFrame({"date": [pd.Timestamp("2024-01-01")], "ticker": ["VN30"], "volume": [1]})

    with pytest.raises(ValueError, match="VNINDEX"):
        trading_calendar(source)


def test_calendar_filter_matches_microsecond_panel_dates():
    dates = pd.date_range("2024-01-01", periods=3).as_unit("us")
    panel = _panel([_row(date, volume=100) for date in dates])
    calendar = pd.DatetimeIndex([dates[0], dates[2]]).as_unit("ns")

    result, stats = clean_vci_prices(panel, calendar)

    assert result.index.get_level_values("date").tolist() == [dates[0], dates[2]]
    assert stats["dropped_not_in_calendar"] == 1


def test_duplicate_keeps_last_and_drops_invalid_closes():
    dates = pd.date_range("2024-02-01", periods=5)
    panel = _panel(
        [
            _row(dates[0], close=10, volume=1),
            _row(dates[0], open_=12, high=13, low=11, close=12, volume=2),
            _row(dates[1], close=np.nan),
            _row(dates[2], close=0),
            _row(dates[3], close=-1),
            _row(dates[4], close=9),
        ]
    )

    result, stats = clean_vci_prices(panel, pd.DatetimeIndex(dates))

    assert result.loc[(dates[0], "AAA"), "close"] == 12
    assert result.index.get_level_values("date").tolist() == [dates[0], dates[4]]
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped_bad_close"] == 3


def test_bad_ohlc_is_flagged_and_open_high_low_are_cleared():
    dates = pd.date_range("2024-03-01", periods=2)
    panel = _panel(
        [
            _row(dates[0], open_=9, high=9, low=8, close=10),
            _row(dates[1], open_=10, high=11, low=0, close=10),
        ]
    )

    result, stats = clean_vci_prices(panel, pd.DatetimeIndex(dates))

    assert result["bad_ohlc"].tolist() == [True, True]
    assert result["open"].isna().all()
    assert result["high"].isna().all()
    assert result["low"].isna().all()
    assert result["close"].tolist() == [10, 10]
    assert stats["flagged_bad_ohlc"] == 2


def test_fill_flag_requires_exact_flat_ohlc_and_valid_prices():
    dates = pd.date_range("2024-04-01", periods=4)
    panel = _panel(
        [
            _row(dates[0], volume=100),
            _row(dates[1], open_=10, high=10, low=10, close=10, volume=0),
            _row(dates[2], open_=10, high=11, low=9, close=10, volume=0),
            _row(dates[3], open_=np.nan, high=10, low=9, close=10, volume=0),
        ]
    )

    result, stats = clean_vci_prices(panel, pd.DatetimeIndex(dates))

    assert result["is_fill"].tolist() == [False, True, False, False]
    assert result["bad_ohlc"].tolist() == [False, False, False, True]
    assert stats["flagged_is_fill"] == 1


def test_listing_trim_keeps_zero_volume_tail_and_removes_never_traded_ticker():
    dates = pd.date_range("2024-05-01", periods=6)
    panel = _panel(
        [
            *[
                _row(date, ticker="AAA", open_=10, high=10, low=10, close=10, volume=0)
                for date in dates[:3]
            ],
            _row(dates[3], ticker="AAA"),
            _row(dates[4], ticker="AAA"),
            _row(dates[5], ticker="AAA", open_=10, high=10, low=10, close=10, volume=0),
            *[
                _row(date, ticker="NEVER", open_=10, high=10, low=10, close=10, volume=0)
                for date in dates
            ],
        ]
    )

    result, stats = clean_vci_prices(panel, pd.DatetimeIndex(dates))

    assert result.index.get_level_values("ticker").unique().tolist() == ["AAA"]
    assert result.index.get_level_values("date").tolist() == list(dates[3:])
    assert result.loc[(dates[5], "AAA"), "tradable"] == np.bool_(False)
    assert stats["dropped_pre_listing"] == 9
    assert stats["tickers_trimmed"] == 1
    assert stats["tickers_never_traded"] == 1


def test_tradable_flags_have_boolean_dtype_and_counts_match_without_mutating_input():
    dates = pd.date_range("2024-06-01", periods=4)
    panel = _panel(
        [
            _row(dates[0]),
            _row(dates[1], open_=10, high=10, low=10, close=10, volume=0),
            _row(dates[2], open_=10, high=11, low=9, close=10, volume=0),
            _row(dates[3], open_=9, high=9, low=8, close=10, volume=100),
        ]
    )
    original = panel.copy(deep=True)

    result, stats = clean_vci_prices(panel, pd.DatetimeIndex(dates))

    assert result["tradable"].tolist() == [True, False, False, False]
    assert result[["bad_ohlc", "is_fill", "tradable"]].dtypes.eq(bool).all()
    assert (
        stats["rows_in"]
        - stats["dropped_not_in_calendar"]
        - stats["dropped_duplicate"]
        - stats["dropped_bad_close"]
        - stats["dropped_pre_listing"]
        == stats["rows_out"]
    )
    assert stats["rows_tradable"] == 1
    pd.testing.assert_frame_equal(panel, original)
