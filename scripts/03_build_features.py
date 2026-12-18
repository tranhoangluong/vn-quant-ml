"""Bước 3: tạo feature, nhãn và báo cáo dataset chỉ gồm mã trong universe."""

from pathlib import Path

import pandas as pd
from _common import setup

from vnqml.data import store
from vnqml.features.build import build_features
from vnqml.labels.forward_returns import make_label
from vnqml.utils.io import load_parquet, save_parquet

args, cfg, log = setup(__doc__)
p = load_parquet(f"{cfg['paths']['interim']}/panel.parquet")
X = build_features(p, cfg)
y = make_label(p, cfg)
ds = X.join(y)
save_parquet(ds, f"{cfg['paths']['processed']}/dataset.parquet")

snapshot_dir = store.snapshot_dir(cfg["paths"]["raw"], cfg["data"].get("snapshot"))
snapshot = snapshot_dir.name.removeprefix("snapshot=")
table_dir = Path(cfg["paths"]["reports"]) / "tables"
table_dir.mkdir(parents=True, exist_ok=True)
summary_path = table_dir / f"dataset_summary_{snapshot}.csv"

summary_rows = []
for name in [*X.columns, "y"]:
    values = ds[name]
    valid = values.dropna()
    first_valid = (
        valid.index.get_level_values("date").min().strftime("%Y-%m-%d") if len(valid) else ""
    )
    summary_rows.append(
        {
            "feature": name,
            "nan_rate": values.isna().mean(),
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "max": values.max(),
            "first_valid_date": first_valid,
        }
    )
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

dates = pd.DatetimeIndex(ds.index.get_level_values("date").unique()).sort_values()
daily_rows = ds.groupby(level="date").size()
log.info(
    "dataset: shape=%s, %d feature, ngày %s..%s, số mã/ngày min/median/max=%d/%.1f/%d",
    ds.shape,
    X.shape[1],
    dates.min().strftime("%Y-%m-%d"),
    dates.max().strftime("%Y-%m-%d"),
    int(daily_rows.min()),
    float(daily_rows.median()),
    int(daily_rows.max()),
)

nan_y = y[y.isna()]
all_dates = pd.DatetimeIndex(p.index.get_level_values("date").unique()).sort_values()
date_position = pd.Series(range(len(all_dates)), index=all_dates)
nan_positions = date_position.reindex(nan_y.index.get_level_values("date")).to_numpy()
at_sample_end = nan_positions + cfg["label"]["horizon"] + 1 >= len(all_dates)
sample_end_count = int(at_sample_end.sum())
other_missing_count = len(nan_y) - sample_end_count
log.info(
    "nhãn y NaN: %d (cuối mẫu: %d; thiếu giá/không còn phiên mã trong horizon, có thể ngừng giao dịch hoặc hủy niêm yết: %d)",
    len(nan_y),
    sample_end_count,
    other_missing_count,
)
log.info("Đã ghi dataset: %s", f"{cfg['paths']['processed']}/dataset.parquet")
log.info("Đã ghi thống kê: %s", summary_path)
