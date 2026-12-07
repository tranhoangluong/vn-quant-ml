import numpy as np
import pandas as pd
import pytest

from vnqml.data.cleaning import add_returns, clean_vci_prices, trading_calendar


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


def _clean_with_returns(panel, calendar):
    out, stats = clean_vci_prices(panel, calendar)
    return add_returns(out), stats


def test_returns_bridge_over_date_outside_calendar():
    dates = pd.date_range("2024-07-01", periods=3)
    panel = _panel(
        [
            _row(dates[0], close=10, volume=100),
            _row(dates[1], close=999, volume=100),
            _row(dates[2], close=11, volume=100),
        ]
    )

    result, stats = _clean_with_returns(panel, pd.DatetimeIndex([dates[0], dates[2]]))

    assert dates[1] not in result.index.get_level_values("date")
    assert result.loc[(dates[2], "AAA"), "ret"] == pytest.approx(11 / 10 - 1)
    assert stats["dropped_not_in_calendar"] == 1


def test_returns_start_after_pre_listing_flat_rows_are_trimmed():
    dates = pd.date_range("2024-08-01", periods=5)
    panel = _panel(
        [
            *[_row(date, open_=10, high=10, low=10, close=10, volume=0) for date in dates[:3]],
            _row(dates[3], open_=10, high=11, low=9, close=10, volume=100),
            _row(dates[4], open_=11, high=12, low=10, close=11, volume=100),
        ]
    )

    result, stats = _clean_with_returns(panel, pd.DatetimeIndex(dates))

    assert result.index.get_level_values("date").tolist() == list(dates[3:])
    assert stats["dropped_pre_listing"] == 3
    assert pd.isna(result.loc[(dates[3], "AAA"), "ret"])
    assert np.isfinite(result.loc[(dates[4], "AAA"), "ret"])


def test_returns_keep_mid_history_flat_fill_row():
    dates = pd.date_range("2024-09-01", periods=3)
    panel = _panel(
        [
            _row(dates[0], open_=10, high=12, low=10, close=11, volume=100),
            _row(dates[1], open_=11, high=11, low=11, close=11, volume=0),
            _row(dates[2], open_=11, high=13, low=11, close=12, volume=100),
        ]
    )

    result, stats = _clean_with_returns(panel, pd.DatetimeIndex(dates))

    fill = result.loc[(dates[1], "AAA")]
    assert (dates[1], "AAA") in result.index
    assert fill["is_fill"]
    assert not fill["tradable"]
    assert fill["ret"] == pytest.approx(0.0)


def test_returns_keep_flat_rows_at_history_end():
    dates = pd.date_range("2024-10-01", periods=4)
    panel = _panel(
        [
            _row(dates[0], open_=9, high=11, low=9, close=10, volume=100),
            _row(dates[1], open_=10, high=12, low=10, close=11, volume=100),
            _row(dates[2], open_=11, high=11, low=11, close=11, volume=0),
            _row(dates[3], open_=11, high=11, low=11, close=11, volume=0),
        ]
    )

    result, stats = _clean_with_returns(panel, pd.DatetimeIndex(dates))

    assert result.index.get_level_values("date").tolist() == list(dates)
    assert result.index.get_level_values("date")[-1] == dates[-1]
    assert result.loc[(dates[2:], "AAA"), "tradable"].tolist() == [False, False]
    assert stats["dropped_pre_listing"] == 0


def test_returns_use_close_when_high_zero_makes_ohlc_invalid():
    dates = pd.date_range("2024-11-01", periods=2)
    panel = _panel(
        [
            _row(dates[0], open_=9, high=11, low=9, close=10, volume=100),
            _row(dates[1], open_=10, high=0, low=9, close=10.5, volume=100),
        ]
    )

    result, stats = _clean_with_returns(panel, pd.DatetimeIndex(dates))

    row = result.loc[(dates[1], "AAA")]
    assert pd.isna(row["open"])
    assert pd.isna(row["high"])
    assert pd.isna(row["low"])
    assert row["close"] == pytest.approx(10.5)
    assert row["bad_ohlc"]
    assert not row["tradable"]
    assert np.isfinite(row["ret"])
    assert row["ret"] == pytest.approx(10.5 / 10 - 1)


def test_returns_bridge_over_dropped_zero_close_without_infinity():
    dates = pd.date_range("2024-12-01", periods=3)
    panel = _panel(
        [
            _row(dates[0], close=10, volume=100),
            _row(dates[1], close=0, volume=100),
            _row(dates[2], close=11, volume=100),
        ]
    )

    result, stats = _clean_with_returns(panel, pd.DatetimeIndex(dates))

    assert dates[1] not in result.index.get_level_values("date")
    assert stats["dropped_bad_close"] == 1
    ret = result.loc[(dates[2], "AAA"), "ret"]
    assert np.isfinite(ret)
    assert ret == pytest.approx(11 / 10 - 1)
