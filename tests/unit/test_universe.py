import pandas as pd

from vnqml.data.universe import load_changes, validate_membership

D1, D2 = pd.Timestamp("2024-01-08"), pd.Timestamp("2024-07-08")


def _membership(baskets):
    rows = [(pd.Timestamp(d), t) for d, tickers in baskets.items() for t in tickers]
    return pd.DataFrame(rows, columns=["effective_date", "ticker"])


def _changes(rows):
    return pd.DataFrame(rows, columns=["effective_date", "added", "removed", "source"]).assign(
        effective_date=lambda c: pd.to_datetime(c["effective_date"])
    )


VALID = _membership({D1: ["AAA", "BBB", "CCC"], D2: ["AAA", "BBB", "DDD"]})
CHANGES = _changes([(D1, "", "", "s"), (D2, "DDD", "CCC", "s")])


def _panel(rows):
    """rows: (date, ticker, tradable)."""
    df = pd.DataFrame(rows, columns=["date", "ticker", "tradable"])
    return df.set_index(["date", "ticker"]).sort_index()


def test_valid_membership_with_matching_changes_has_no_errors():
    assert validate_membership(VALID, CHANGES, size=3) == []


def test_wrong_basket_size_and_duplicates_are_reported_with_date():
    missing = _membership({D1: ["AAA", "BBB"], D2: ["AAA", "BBB", "DDD", "EEE"]})
    errors = validate_membership(missing, size=3)
    assert any("2024-01-08" in e and "2 mã" in e for e in errors)
    assert any("2024-07-08" in e and "4 mã" in e for e in errors)

    dup = pd.concat([VALID, VALID.iloc[[0]]], ignore_index=True).sort_values("effective_date")
    errors = validate_membership(dup, size=3)
    assert any("2024-01-08" in e and "AAA" in e and "trùng" in e for e in errors)


def test_unsorted_effective_dates_are_reported():
    errors = validate_membership(VALID.iloc[::-1], size=3)
    assert any("tăng dần" in e for e in errors)


def test_changes_mismatch_is_reported_and_unknown_is_skipped():
    wrong = _changes([(D1, "", "", "s"), (D2, "EEE", "CCC", "s")])
    errors = validate_membership(VALID, wrong, size=3)
    assert len(errors) == 1 and "added" in errors[0] and "EEE" in errors[0]

    unknown = _changes([(D1, "", "", "s"), (D2, "?", "CCC", "s")])
    assert validate_membership(VALID, unknown, size=3) == []

    missing_row = _changes([(D1, "", "", "s")])
    errors = validate_membership(VALID, missing_row, size=3)
    assert any("2024-07-08" in e and "changes" in e for e in errors)


def test_ticker_not_tradable_on_effective_session_is_reported():
    # D1 là thứ Hai; phiên đầu tiên >= D1 là D1. D2 không có phiên → dùng phiên sau đó.
    d2_next = D2 + pd.Timedelta(days=1)
    panel = _panel(
        [
            *[(D1, t, True) for t in ["AAA", "BBB", "CCC"]],
            (d2_next, "AAA", True),
            (d2_next, "BBB", False),
            (d2_next, "DDD", True),
        ]
    )
    errors = validate_membership(VALID, panel=panel, size=3)
    assert errors == ["2024-07-08: mã BBB không tradable ở phiên 2024-07-09"]


def test_load_changes_reads_empty_and_unknown_cells(tmp_path):
    path = tmp_path / "changes.csv"
    path.write_text(
        "# comment\neffective_date,added,removed,source\n"
        "2024-07-08,CTG EIB,?,suy luận\n2025-01-06,,,không đổi\n",
        encoding="utf-8",
    )
    c = load_changes(path)
    assert c["effective_date"].tolist() == [D2, pd.Timestamp("2025-01-06")]
    assert c["added"].tolist() == ["CTG EIB", ""]
    assert c["removed"].tolist() == ["?", ""]
