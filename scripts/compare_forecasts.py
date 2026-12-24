"""So sánh dự báo của nhiều config trên cùng giai đoạn test.

Đọc run mới nhất của mỗi config trong experiments/, tính IC theo ngày và ghi:
- reports/tables/forecast_comparison_<snapshot>.csv: IC, các t-stat, spread, và chênh
  lệch IC so với config tham chiếu (t-stat Newey-West lag dài);
- reports/tables/forecast_ic_by_year_comparison_<snapshot>.csv: IC trung bình theo năm;
- reports/figures/forecast_cum_ic_<snapshot>.png: IC cộng dồn theo thời gian.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from _common import setup

from vnqml.evaluation.metrics import ic_difference, ic_series, ic_summary, quantile_spread
from vnqml.utils.io import load_parquet

DEFAULT_CONFIGS = ["E00_baseline_momentum", "E00b_baseline_ridge", "E01_lgbm_point"]


def _args(p):
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="stem của file config")
    p.add_argument("--reference", default="E01_lgbm_point", help="config để so chênh lệch IC")


def latest_run(run_dir: Path, config: str) -> Path:
    runs = sorted(p for p in run_dir.glob(f"*_{config}") if (p / "predictions.parquet").exists())
    if not runs:
        raise FileNotFoundError(f"Chưa có run nào của {config} trong {run_dir}")
    return runs[-1]


args, cfg, log = setup(__doc__, _args)
if args.reference not in args.configs:
    raise ValueError(f"--reference {args.reference} phải nằm trong --configs")
horizon = cfg["label"]["horizon"]
long_lags = cfg.get("evaluation", {}).get("nw_lags_long") or horizon - 1
run_dir = Path(cfg["project"]["run_dir"])

ics, spreads, runs = {}, {}, {}
for config in args.configs:
    run = latest_run(run_dir, config)
    preds = load_parquet(run / "predictions.parquet")
    ics[config] = ic_series(preds["pred"], preds["y"])
    spreads[config] = quantile_spread(preds["pred"], preds["y"])
    runs[config] = run.name
    log.info("%s: %s (%d ngày)", config, run.name, ics[config].notna().sum())

common = pd.concat(ics, axis=1).dropna().index
if any(len(ic.dropna()) != len(common) for ic in ics.values()):
    log.warning("Các run không cùng tập ngày test; so sánh trên %d ngày chung", len(common))

rows = []
for config in args.configs:
    ic = ics[config].reindex(common)
    row = {"config": config, "run": runs[config]}
    row.update(ic_summary(ic, horizon=horizon, long_lags=long_lags))
    row["quantile_spread_mean"] = spreads[config].reindex(common).mean()
    if config != args.reference:
        diff = ic_difference(ics[args.reference].reindex(common), ic, lags=long_lags)
        row["ref_minus_this_ic"] = diff["ic_diff_mean"]
        row["ref_minus_this_tstat_nw_long"] = diff["ic_diff_tstat_nw"]
    rows.append(row)
comparison = pd.DataFrame(rows)

by_year = pd.DataFrame({c: ics[c].reindex(common) for c in args.configs})
by_year = by_year.groupby(by_year.index.year).mean()
by_year.index.name = "year"

snapshot = cfg["data"].get("snapshot") or "latest"
reports = Path(cfg["paths"]["reports"])
(reports / "tables").mkdir(parents=True, exist_ok=True)
(reports / "figures").mkdir(parents=True, exist_ok=True)
comparison.to_csv(reports / "tables" / f"forecast_comparison_{snapshot}.csv", index=False)
by_year.to_csv(reports / "tables" / f"forecast_ic_by_year_comparison_{snapshot}.csv")

fig, ax = plt.subplots(figsize=(11, 5))
for config in args.configs:
    ax.plot(common, ics[config].reindex(common).cumsum(), lw=1.4, label=config)
ax.axhline(0, color="black", lw=0.6)
ax.set_xlabel("Ngày")
ax.set_ylabel("IC cộng dồn")
ax.set_title(f"IC Spearman cộng dồn trên giai đoạn test (nhãn {horizon} phiên)")
ax.legend()
ax.grid(alpha=0.25)
fig_path = reports / "figures" / f"forecast_cum_ic_{snapshot}.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)

with pd.option_context("display.width", 200, "display.max_columns", 20):
    log.info("So sánh (tham chiếu %s, NW lag dài %d):\n%s", args.reference, long_lags, comparison)
log.info("Đã ghi bảng và hình vào %s", reports)
