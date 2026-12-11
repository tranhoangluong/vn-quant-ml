"""Bước 2: làm sạch giá, tính lợi suất và cờ trần/sàn, tạo panel interim.

Với ``data.source: vci``, làm sạch theo lịch VNINDEX và lưu thống kê vào
``reports/tables/cleaning_summary_<snapshot>.csv``. Với ``data.source: csv``,
dùng cách làm sạch cơ bản, bỏ qua bước làm sạch riêng cho VCI.
"""

from pathlib import Path

import pandas as pd
from _common import setup

from vnqml.data import store
from vnqml.data.cleaning import (
    add_returns,
    basic_clean,
    clean_vci_prices,
    flag_price_limits,
    load_listing_overrides,
    trading_calendar,
)
from vnqml.data.loaders import to_panel
from vnqml.data.universe import load_membership, membership_mask
from vnqml.utils.io import save_parquet

args, cfg, log = setup(__doc__)
source = cfg["data"].get("source", "vci")
if source not in {"vci", "csv"}:
    raise ValueError(f"data.source phải là 'vci' hoặc 'csv', nhận được: {source!r}")

raw = cfg["paths"]["raw"]
snap = store.snapshot_dir(raw, cfg["data"].get("snapshot"))
snap_name = snap.name.removeprefix("snapshot=")
log.info("Dùng snapshot dữ liệu: %s", snap_name)

p = to_panel(store.read_prices(raw, snap_name))
if source == "vci":
    cal = trading_calendar(store.read_dataset(raw, "index", snap_name))
    listing_start = load_listing_overrides(cfg["data"].get("listing_overrides_file"))
    p, stats = clean_vci_prices(p, cal, listing_start=listing_start)
    for key, value in stats.items():
        log.info("%s: %s", key, f"{value:,}")

    summary_dir = Path(cfg["paths"]["reports"]) / "tables"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / f"cleaning_summary_{snap_name}.csv"
    pd.DataFrame(list(stats.items()), columns=["step", "count"]).to_csv(summary_path, index=False)
    log.info("Đã ghi tóm tắt làm sạch: %s", summary_path)
else:
    p = basic_clean(p)
    log.info("Bỏ qua clean_vci_prices vì source=csv")

p = flag_price_limits(add_returns(p), cfg["market"]["price_limit"])
p["in_universe"] = membership_mask(p.index, load_membership(cfg["data"]["membership_file"]))
save_parquet(p, f"{cfg['paths']['interim']}/panel.parquet")
if "tradable" in p:
    log.info(
        "panel: %s, tỷ lệ in_universe=%.2f, tỷ lệ tradable=%.2f",
        p.shape,
        p["in_universe"].mean(),
        p["tradable"].mean(),
    )
else:
    log.info("panel: %s, tỷ lệ in_universe=%.2f", p.shape, p["in_universe"].mean())
