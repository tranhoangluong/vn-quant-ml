"""Tạo bảng CSV và hình EDA cho panel VN30 của snapshot cấu hình."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import setup
from scipy.stats import norm

from vnqml.data import store
from vnqml.data.eda import (
    cross_sectional_corr,
    index_regimes,
    limit_hit_rate_by_year,
    liquidity_by_year,
    membership_turnover,
    return_stats_by_year,
    ticker_data_quality,
    universe_coverage,
)
from vnqml.data.universe import load_membership

args, cfg, log = setup(__doc__)
snapshot_dir = store.snapshot_dir(cfg["paths"]["raw"], cfg["data"].get("snapshot"))
snapshot = snapshot_dir.name.removeprefix("snapshot=")
panel = pd.read_parquet(Path(cfg["paths"]["interim"]) / "panel.parquet")
membership = load_membership(cfg["data"]["membership_file"])
index_data = store.read_dataset(cfg["paths"]["raw"], "index", snapshot)
index_data["date"] = pd.to_datetime(index_data["date"])
vn30_close = index_data.loc[index_data["ticker"].eq("VN30")].set_index("date")["close"].sort_index()

tables = {
    "universe_coverage": universe_coverage(panel),
    "return_stats_by_year": return_stats_by_year(panel),
    "limit_hit_rate_by_year": limit_hit_rate_by_year(panel),
    "liquidity_by_year": liquidity_by_year(panel),
    "ticker_data_quality": ticker_data_quality(panel),
    "membership_turnover": membership_turnover(membership),
    "cross_sectional_corr": cross_sectional_corr(panel),
    "index_regimes": index_regimes(vn30_close),
}

table_dir = Path(cfg["paths"]["reports"]) / "tables"
figure_dir = Path(cfg["paths"]["reports"]) / "figures"
table_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)

for name, table in tables.items():
    path = table_dir / f"eda_{name}_{snapshot}.csv"
    table.to_csv(path, index=False, date_format="%Y-%m-%d")
    log.info("Đã ghi bảng: %s (%s dòng)", path, len(table))

flagged_ohlc = panel.loc[
    panel["bad_ohlc"].fillna(False),
    ["in_universe", "bad_ohlc"],
].reset_index()
flagged_ohlc["in_universe"] = flagged_ohlc["in_universe"].fillna(False).astype(bool)
bad_ohlc_by_ticker = (
    flagged_ohlc.groupby("ticker", sort=False)
    .agg(
        n_bad_ohlc=("bad_ohlc", "size"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        n_bad_ohlc_in_universe=("in_universe", "sum"),
    )
    .reset_index()
    .sort_values("n_bad_ohlc", ascending=False, kind="stable")
    .reset_index(drop=True)
)
bad_ohlc_path = table_dir / f"eda_bad_ohlc_by_ticker_{snapshot}.csv"
bad_ohlc_by_ticker.to_csv(bad_ohlc_path, index=False, date_format="%Y-%m-%d")
log.info("Đã ghi tổng hợp bad_ohlc theo mã: %s (%s mã)", bad_ohlc_path, len(bad_ohlc_by_ticker))

coverage = tables["universe_coverage"]
missing_days = coverage.loc[coverage["is_incomplete"]].copy()
missing_path = table_dir / f"eda_universe_coverage_missing_{snapshot}.csv"
missing_days.to_csv(missing_path, index=False, date_format="%Y-%m-%d")
log.info("Đã ghi ngày có dưới 30 mã quan sát: %s (%s ngày)", missing_path, len(missing_days))


def save_figure(name: str) -> Path:
    path = figure_dir / f"eda_{name}_{snapshot}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Đã ghi hình: %s", path)
    return path


returns = panel.loc[
    panel["in_universe"].fillna(False) & ~panel["is_fill"].fillna(False), "ret"
].dropna()
returns = returns[np.isfinite(returns)]
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(returns, bins=150, density=True, alpha=0.65, color="steelblue", label="Lợi suất thực tế")
mean, std = returns.mean(), returns.std()
if np.isfinite(std) and std > 0:
    x = np.linspace(returns.quantile(0.001), returns.quantile(0.999), 600)
    ax.plot(
        x, norm.pdf(x, loc=mean, scale=std), color="darkorange", lw=2, label="Chuẩn khớp mean/std"
    )
ax.set_yscale("log")
ax.set_xlabel("Lợi suất ngày")
ax.set_ylabel("Mật độ (thang log)")
ax.set_title(f"Phân phối lợi suất ngày VN30, mean={mean:.4%}, std={std:.4%}")
ax.legend()
save_figure("daily_returns")

limit_rates = tables["limit_hit_rate_by_year"]
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(limit_rates["year"], limit_rates["limit_up_rate"] * 100, marker="o", label="Chạm trần")
ax.plot(limit_rates["year"], limit_rates["limit_down_rate"] * 100, marker="o", label="Chạm sàn")
ax.set_xlabel("Năm")
ax.set_ylabel("Tỷ lệ phiên (%)")
ax.set_title("Tỷ lệ phiên chạm trần/sàn theo năm")
ax.legend()
ax.grid(alpha=0.25)
save_figure("limit_hits")

corr = tables["cross_sectional_corr"]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(corr["period"], corr["mean_pairwise_corr"], color="purple", lw=1.5)
ax.set_xlabel("Tháng")
ax.set_ylabel("Tương quan cặp trung bình")
ax.set_title("Tương quan tiết diện lợi suất VN30 theo tháng")
ax.grid(alpha=0.25)
fig.autofmt_xdate()
save_figure("cross_sectional_corr")

regimes = tables["index_regimes"]
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(regimes["date"], regimes["drawdown"] * 100, color="firebrick", lw=1.4)
for year in (2018, 2020, 2022):
    ax.axvspan(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"), alpha=0.08)
ax.axhline(0, color="black", lw=0.7)
ax.set_xlabel("Ngày")
ax.set_ylabel("Drawdown từ đỉnh (%)")
ax.set_title("Drawdown chỉ số VN30")
ax.grid(alpha=0.2)
save_figure("vn30_drawdown")

turnover = tables["membership_turnover"].dropna(subset=["n_added", "n_removed"])
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(turnover))
ax.bar(x, turnover["n_added"], label="Mã thêm", color="seagreen")
ax.bar(x, -turnover["n_removed"], label="Mã bớt", color="indianred")
ax.set_xticks(x, pd.to_datetime(turnover["effective_date"]).dt.strftime("%Y-%m"), rotation=45)
ax.set_xlabel("Kỳ hiệu lực")
ax.set_ylabel("Số mã")
ax.set_title("Thay đổi thành phần VN30 giữa các kỳ")
ax.legend()
ax.grid(axis="y", alpha=0.2)
save_figure("membership_turnover")
