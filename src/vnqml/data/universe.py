"""Universe VN30 theo thời điểm (point-in-time).

Mỗi ngày giao dịch chỉ được phép chọn các mã thuộc VN30 *tại ngày đó*, theo file
`data/external/vn30_membership.csv` dạng snapshot (effective_date, ticker).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_membership(path: str) -> pd.DataFrame:
    m = pd.read_csv(path, comment="#", parse_dates=["effective_date"])
    return m.sort_values("effective_date")


def membership_mask(index: pd.MultiIndex, membership: pd.DataFrame) -> pd.Series:
    """True nếu (date, ticker) thuộc rổ có hiệu lực gần nhất <= date."""
    snapshots = {d: set(g["ticker"]) for d, g in membership.groupby("effective_date")}
    eff_dates = pd.DatetimeIndex(sorted(snapshots))
    dates = index.get_level_values("date")
    pos = eff_dates.searchsorted(dates, side="right") - 1
    tickers = index.get_level_values("ticker")
    vals = [p >= 0 and t in snapshots[eff_dates[p]] for p, t in zip(pos, tickers)]
    return pd.Series(vals, index=index, name="in_universe")


UNKNOWN = "?"


def _tickers(cell) -> set[str] | None:
    """Chuỗi mã cách nhau bởi dấu cách → tập mã. Rỗng → tập rỗng, "?" → None (chưa rõ)."""
    if pd.isna(cell) or not str(cell).strip():
        return set()
    parts = str(cell).split()
    return None if UNKNOWN in parts else set(parts)


def load_changes(path: str | Path) -> pd.DataFrame:
    """Đọc vn30_changes.csv: effective_date, added, removed, source.

    `added`/`removed` là chuỗi mã cách nhau bởi dấu cách; rỗng = không đổi; "?" = chưa rõ.
    """
    c = pd.read_csv(
        path, comment="#", parse_dates=["effective_date"], dtype={"added": str, "removed": str}
    )
    c[["added", "removed"]] = c[["added", "removed"]].fillna("")
    return c.sort_values("effective_date").reset_index(drop=True)


def validate_membership(
    membership: pd.DataFrame,
    changes: pd.DataFrame | None = None,
    panel: pd.DataFrame | None = None,
    size: int = 30,
) -> list[str]:
    """Kiểm tra file thành phần rổ, trả về danh sách lỗi (rỗng = hợp lệ). Không raise.

    a) mỗi kỳ đúng `size` mã, không trùng (effective_date, ticker);
    b) effective_date tăng dần theo thứ tự trong file;
    c) có `changes`: mã thêm/bớt giữa hai kỳ liên tiếp khớp dòng changes của kỳ sau
       ("?" = chưa rõ → bỏ qua vế đó);
    d) có `panel` (index date, ticker; cột tradable): mỗi mã của kỳ phải tradable ở phiên
       giao dịch đầu tiên >= effective_date.
    """
    errors: list[str] = []
    m = membership.copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"])

    dup = m[m.duplicated(["effective_date", "ticker"], keep=False)]
    for (d, t), _ in dup.groupby(["effective_date", "ticker"]):
        errors.append(f"{d.date()}: mã {t} bị trùng")

    if not m["effective_date"].is_monotonic_increasing:
        errors.append("effective_date không tăng dần theo thứ tự trong file")

    baskets = {d: set(g["ticker"]) for d, g in m.groupby("effective_date")}
    dates = sorted(baskets)
    for d in dates:
        if len(baskets[d]) != size:
            errors.append(f"{d.date()}: có {len(baskets[d])} mã, cần {size}")

    if changes is not None:
        by_date = {row.effective_date: row for row in changes.itertuples(index=False)}
        for prev, cur in zip(dates, dates[1:]):
            row = by_date.get(cur)
            if row is None:
                errors.append(f"{cur.date()}: không có dòng tương ứng trong changes")
                continue
            actual = {
                "added": baskets[cur] - baskets[prev],
                "removed": baskets[prev] - baskets[cur],
            }
            for col in ("added", "removed"):
                want = _tickers(getattr(row, col))
                if want is not None and want != actual[col]:
                    errors.append(
                        f"{cur.date()}: {col} theo changes {sorted(want)}"
                        f" khác thực tế {sorted(actual[col])}"
                    )

    if panel is not None:
        trading_days = pd.DatetimeIndex(panel.index.get_level_values("date").unique()).sort_values()
        tradable = panel["tradable"]
        for d in dates:
            pos = trading_days.searchsorted(d)
            if pos >= len(trading_days):
                errors.append(f"{d.date()}: không có phiên giao dịch nào từ ngày này trong panel")
                continue
            day = trading_days[pos]
            on_day = tradable.xs(day, level="date")
            ok = set(on_day.index[on_day.to_numpy(dtype=bool)])
            for t in sorted(baskets[d] - ok):
                errors.append(f"{d.date()}: mã {t} không tradable ở phiên {day.date()}")

    return errors
