"""Bước 4: walk-forward train + conformal → experiments/<run>/predictions.parquet

Ghi thêm vào reports/: IC theo năm/fold, bảng tổng hợp và (nếu mô hình có) feature
importance theo fold kèm hình.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from _common import setup

from vnqml.evaluation.metrics import coverage, ic_series, ic_summary, quantile_spread
from vnqml.evaluation.walkforward import run_walkforward
from vnqml.utils.io import load_parquet, new_run_dir, save_json, save_parquet


def _summary_row(preds: pd.DataFrame, horizon: int, long_lags: int | None) -> dict:
    ic = ic_series(preds["pred"], preds["y"])
    summary = ic_summary(ic, horizon=horizon, long_lags=long_lags)
    spread = quantile_spread(preds["pred"], preds["y"])
    summary["quantile_spread_mean"] = spread.mean()
    return summary


def _grouped_summary(
    preds: pd.DataFrame, horizon: int, long_lags: int | None, group: pd.Series
) -> pd.DataFrame:
    ic = ic_series(preds["pred"], preds["y"])
    spreads = quantile_spread(preds["pred"], preds["y"])
    keys = group.groupby(level="date").first().reindex(ic.index)
    rows = []
    for key, dates in keys.groupby(keys, sort=True).groups.items():
        day_ic = ic.loc[dates]
        day_spread = spreads.reindex(dates)
        row = ic_summary(day_ic, horizon=horizon, long_lags=long_lags)
        row["quantile_spread_mean"] = day_spread.mean()
        rows.append({"group": key, **row})
    return pd.DataFrame(rows)


def _importance_table(diagnostics: list[dict]) -> pd.DataFrame | None:
    """Feature × fold. Với gain (LightGBM) thêm tỷ trọng gain trung bình qua các fold."""
    parts = {f"fold_{d['fold']}": d["importance"] for d in diagnostics}
    parts = {k: v for k, v in parts.items() if v is not None}
    if not parts:
        return None
    table = pd.DataFrame(parts)
    kind = next(iter(parts.values())).name
    table.index.name = "feature"
    if kind == "gain":
        share = table / table.sum()
        table["mean_share"] = share.mean(axis=1)
        table["min_share"] = share.min(axis=1)
        table["max_share"] = share.max(axis=1)
        return table.sort_values("mean_share", ascending=False)
    folds = table.columns
    table["mean"] = table[folds].mean(axis=1)
    table["min"] = table[folds].min(axis=1)
    table["max"] = table[folds].max(axis=1)
    return table.reindex(table["mean"].abs().sort_values(ascending=False).index)


def _plot_importance(table: pd.DataFrame, title: str, path: Path) -> None:
    col = "mean_share" if "mean_share" in table else "mean"
    lo, hi = ("min_share", "max_share") if col == "mean_share" else ("min", "max")
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(t))))
    ax.barh(t.index, t[col], color="steelblue")
    ax.errorbar(
        t[col],
        t.index,
        xerr=[t[col] - t[lo], t[hi] - t[col]],
        fmt="none",
        ecolor="black",
        lw=0.8,
        capsize=2,
    )
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Tỷ trọng gain (TB qua fold)" if col == "mean_share" else "Hệ số (TB qua fold)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


args, cfg, log = setup(__doc__)
horizon = cfg["label"]["horizon"]
long_lags = cfg.get("evaluation", {}).get("nw_lags_long")
ds = load_parquet(f"{cfg['paths']['processed']}/dataset.parquet")
y = ds.pop("y")
run = new_run_dir(cfg)
diagnostics: list[dict] = []
preds = run_walkforward(ds, y, cfg, log=log.info, diagnostics=diagnostics)
save_parquet(preds, run / "predictions.parquet")
m = _summary_row(preds, horizon, long_lags)
if cfg["uncertainty"].get("method", "none") != "none":
    m["coverage"] = coverage(preds["y"].to_numpy(), preds["lo"].to_numpy(), preds["hi"].to_numpy())
m["run"] = run.name
save_json(m, run / "metrics_forecast.json")

config = Path(cfg["_meta"]["config_path"]).stem
snapshot = cfg["data"].get("snapshot") or "latest"
reports = Path(cfg["paths"]["reports"])
tables, figures = reports / "tables", reports / "figures"
tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

by_year = _grouped_summary(
    preds,
    horizon,
    long_lags,
    pd.Series(preds.index.get_level_values("date").year, index=preds.index),
).rename(columns={"group": "year"})
fold_info = pd.DataFrame([{k: v for k, v in d.items() if k != "importance"} for d in diagnostics])
by_fold = (
    _grouped_summary(preds, horizon, long_lags, preds["fold"])
    .rename(columns={"group": "fold"})
    .merge(fold_info, on="fold", how="left")
)
if by_fold["best_iteration"].isna().all():
    by_fold = by_fold.drop(columns="best_iteration")
by_year.to_csv(tables / f"forecast_ic_by_year_{config}_{snapshot}.csv", index=False)
by_fold.to_csv(tables / f"forecast_ic_by_fold_{config}_{snapshot}.csv", index=False)
pd.DataFrame([m]).to_csv(tables / f"forecast_summary_{config}_{snapshot}.csv", index=False)

importance = _importance_table(diagnostics)
if importance is not None:
    importance.to_csv(tables / f"forecast_importance_{config}_{snapshot}.csv")
    fig_path = figures / f"forecast_importance_{config}_{snapshot}.png"
    _plot_importance(
        importance, f"Feature importance qua {len(diagnostics)} fold — {config}", fig_path
    )
    log.info("Đã ghi importance: %s", fig_path)
log.info("%s → %s", m, run)
