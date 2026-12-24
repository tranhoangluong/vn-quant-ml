"""Bước 4: walk-forward train + conformal → experiments/<run>/predictions.parquet"""

from pathlib import Path

import pandas as pd
from _common import setup

from vnqml.evaluation.metrics import coverage, ic_series, ic_summary, quantile_spread
from vnqml.evaluation.walkforward import run_walkforward
from vnqml.utils.io import load_parquet, new_run_dir, save_json, save_parquet


def _summary_row(preds: pd.DataFrame, horizon: int) -> dict:
    ic = ic_series(preds["pred"], preds["y"])
    summary = ic_summary(ic, horizon=horizon)
    spread = quantile_spread(preds["pred"], preds["y"])
    summary["quantile_spread_mean"] = spread.mean()
    return summary


def _grouped_summary(preds: pd.DataFrame, horizon: int, group: pd.Series) -> pd.DataFrame:
    ic = ic_series(preds["pred"], preds["y"])
    spreads = quantile_spread(preds["pred"], preds["y"])
    keys = group.groupby(level="date").first().reindex(ic.index)
    rows = []
    for key, dates in keys.groupby(keys, sort=True).groups.items():
        day_ic = ic.loc[dates]
        day_spread = spreads.reindex(dates)
        row = ic_summary(day_ic, horizon=horizon)
        row["quantile_spread_mean"] = day_spread.mean()
        rows.append({"group": key, **row})
    return pd.DataFrame(rows)


args, cfg, log = setup(__doc__)
ds = load_parquet(f"{cfg['paths']['processed']}/dataset.parquet")
y = ds.pop("y")
run = new_run_dir(cfg)
preds = run_walkforward(ds, y, cfg, log=log.info)
save_parquet(preds, run / "predictions.parquet")
m = _summary_row(preds, cfg["label"]["horizon"])
if cfg["uncertainty"].get("method", "none") != "none":
    m["coverage"] = coverage(preds["y"].to_numpy(), preds["lo"].to_numpy(), preds["hi"].to_numpy())
save_json(m, run / "metrics_forecast.json")

config = Path(cfg["_meta"]["config_path"]).stem
snapshot = cfg["data"].get("snapshot") or "latest"
tables = Path(cfg["paths"]["reports"]) / "tables"
tables.mkdir(parents=True, exist_ok=True)

by_year = _grouped_summary(
    preds,
    cfg["label"]["horizon"],
    pd.Series(preds.index.get_level_values("date").year, index=preds.index),
)
by_year = by_year.rename(columns={"group": "year"})
by_fold = _grouped_summary(preds, cfg["label"]["horizon"], preds["fold"])
by_fold = by_fold.rename(columns={"group": "fold"})
summary = pd.DataFrame([m])
by_year.to_csv(tables / f"forecast_ic_by_year_{config}_{snapshot}.csv", index=False)
by_fold.to_csv(tables / f"forecast_ic_by_fold_{config}_{snapshot}.csv", index=False)
summary.to_csv(tables / f"forecast_summary_{config}_{snapshot}.csv", index=False)
log.info("%s → %s", m, run)
