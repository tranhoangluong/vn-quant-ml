"""Kiểm tra file thành phần VN30 (data/external/vn30_membership.csv).

So với vn30_changes.csv (mã thêm/bớt từng kỳ) và với panel giá đã làm sạch
(data/interim/panel.parquet, nếu đã chạy bước 02). Thoát với mã 1 nếu có lỗi.

python scripts/check_membership.py
"""

import sys
from pathlib import Path

import pandas as pd
from _common import setup

from vnqml.data.universe import load_changes, load_membership, validate_membership

args, cfg, log = setup(__doc__)
membership = load_membership(cfg["data"]["membership_file"])
changes_path = Path(cfg["paths"]["external"]) / "vn30_changes.csv"
changes = load_changes(changes_path) if changes_path.exists() else None
if changes is None:
    log.warning("Không có %s, bỏ qua kiểm tra thay đổi từng kỳ", changes_path)

panel_path = Path(cfg["paths"]["interim"]) / "panel.parquet"
panel = pd.read_parquet(panel_path, columns=["tradable"]) if panel_path.exists() else None
if panel is None:
    log.warning("Không có %s, bỏ qua kiểm tra giao dịch (chạy bước 02 trước)", panel_path)

errors = validate_membership(membership, changes, panel)
for e in errors:
    log.error(e)

dates = membership["effective_date"]
first, last = dates.min(), dates.max()
log.info("%d kỳ, phủ %s → %s", dates.nunique(), first.date(), last.date())
start = pd.Timestamp(cfg["data"]["start"])
if first > start:
    log.warning(
        "Kỳ đầu (%s) muộn hơn data.start (%s): in_universe=False trước kỳ đầu",
        first.date(),
        start.date(),
    )
log.info("%d lỗi", len(errors))
sys.exit(1 if errors else 0)
