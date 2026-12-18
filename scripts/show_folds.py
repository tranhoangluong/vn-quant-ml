"""Ghi cấu trúc các fold walk-forward và khoảng embargo thực tế."""

from pathlib import Path

import pandas as pd
from _common import setup

from vnqml.data import store
from vnqml.evaluation.splits import slice_dates, walk_forward
from vnqml.utils.io import load_parquet

args, cfg, log = setup(__doc__)
dataset = load_parquet(f"{cfg['paths']['processed']}/dataset.parquet")
dates = pd.DatetimeIndex(dataset.index.get_level_values("date").unique()).sort_values()
folds = walk_forward(dates, cfg)
table_dir = Path(cfg["paths"]["reports"]) / "tables"
table_dir.mkdir(parents=True, exist_ok=True)
snapshot_dir = store.snapshot_dir(cfg["paths"]["raw"], cfg["data"].get("snapshot"))
snapshot = snapshot_dir.name.removeprefix("snapshot=")
output_path = table_dir / f"walkforward_folds_{snapshot}.csv"


def describe_span(span):
    rows = slice_dates(dataset, span)
    sessions = dates[(dates >= span[0]) & (dates <= span[1])]
    return len(sessions), len(rows)


def embargo_sessions(left_end, right_start):
    return int(((dates > left_end) & (dates < right_start)).sum())


rows = []
for fold in folds:
    train_sessions, train_rows = describe_span(fold.train)
    valid_sessions, valid_rows = describe_span(fold.valid)
    test_sessions, test_rows = describe_span(fold.test)
    rows.append(
        {
            "fold": fold.k,
            "train_start": fold.train[0],
            "train_end": fold.train[1],
            "train_sessions": train_sessions,
            "train_rows": train_rows,
            "valid_start": fold.valid[0],
            "valid_end": fold.valid[1],
            "valid_sessions": valid_sessions,
            "valid_rows": valid_rows,
            "test_start": fold.test[0],
            "test_end": fold.test[1],
            "test_sessions": test_sessions,
            "test_rows": test_rows,
            "embargo_train_valid_sessions": embargo_sessions(fold.train[1], fold.valid[0]),
            "embargo_valid_test_sessions": embargo_sessions(fold.valid[1], fold.test[0]),
        }
    )

fold_table = pd.DataFrame(rows)
fold_table.to_csv(output_path, index=False, date_format="%Y-%m-%d")
log.info("snapshot: %s", snapshot)
log.info("dataset: %s, %d phiên", dataset.shape, len(dates))
log.info("Số fold: %d", len(fold_table))
for row in rows:
    log.info(
        "fold %d: train %s..%s (%d phiên, %d dòng), valid %s..%s (%d phiên, %d dòng), "
        "test %s..%s (%d phiên, %d dòng), embargo train→valid=%d, valid→test=%d phiên",
        row["fold"],
        row["train_start"].strftime("%Y-%m-%d"),
        row["train_end"].strftime("%Y-%m-%d"),
        row["train_sessions"],
        row["train_rows"],
        row["valid_start"].strftime("%Y-%m-%d"),
        row["valid_end"].strftime("%Y-%m-%d"),
        row["valid_sessions"],
        row["valid_rows"],
        row["test_start"].strftime("%Y-%m-%d"),
        row["test_end"].strftime("%Y-%m-%d"),
        row["test_sessions"],
        row["test_rows"],
        row["embargo_train_valid_sessions"],
        row["embargo_valid_test_sessions"],
    )
log.info("Đã ghi bảng fold: %s", output_path)
