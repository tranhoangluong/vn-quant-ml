"""Vòng lặp walk-forward: train → valid (early stopping + calibration) → test."""

from __future__ import annotations

import pandas as pd

from ..models import get_model
from ..uncertainty import get_calibrator
from .splits import slice_dates, walk_forward


def run_walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict,
    log=print,
    diagnostics: list[dict] | None = None,
) -> pd.DataFrame:
    """Chạy walk-forward và trả dự báo test của mọi fold.

    Nếu truyền `diagnostics` (một list), mỗi fold thêm một dict: số dòng train/valid/test,
    `best_iteration` (nếu mô hình có) và `importance` (pd.Series hoặc None).
    """
    data = X.join(y, how="inner").dropna(subset=[y.name])
    folds = walk_forward(data.index.get_level_values("date"), cfg)
    feats = list(X.columns)
    outs = []
    for f in folds:
        tr, va, te = (slice_dates(data, s) for s in (f.train, f.valid, f.test))
        name = cfg["model"]["name"]
        params = cfg["model"].get("params", {}).get(name, {})
        model = get_model(name, params)
        model.fit(tr[feats], tr[y.name], va[feats], va[y.name])
        cal = get_calibrator(cfg["uncertainty"])
        cal.fit(va[y.name].to_numpy(), model.predict(va[feats]))
        pred = model.predict(te[feats])
        lo, hi = cal.predict_online(te[y.name], pred, horizon=cfg["label"]["horizon"])
        outs.append(
            pd.DataFrame(
                {"pred": pred, "lo": lo, "hi": hi, "y": te[y.name], "fold": f.k}, index=te.index
            )
        )
        best_iteration = getattr(model, "best_iteration", None)
        if diagnostics is not None:
            diagnostics.append(
                {
                    "fold": f.k,
                    "n_train": len(tr),
                    "n_valid": len(va),
                    "n_test": len(te),
                    "best_iteration": best_iteration,
                    "importance": model.feature_importance(),
                }
            )
        extra = f", best_iteration={best_iteration}" if best_iteration is not None else ""
        log(f"fold {f.k}: test {f.test[0]:%Y-%m-%d}..{f.test[1]:%Y-%m-%d}, n={len(te)}{extra}")
    return pd.concat(outs).sort_index()
