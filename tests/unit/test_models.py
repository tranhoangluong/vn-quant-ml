import numpy as np
import pandas as pd

from vnqml.evaluation.walkforward import run_walkforward
from vnqml.features.build import build_features
from vnqml.labels.forward_returns import make_label
from vnqml.models import get_model


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(-0.5, 0.5, size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series(2.0 * X["a"] - 1.0 * X["b"] + rng.normal(0, 0.05, n), name="y")
    return X, y


def test_ridge_importance_is_signed_coefficient_per_feature():
    X, y = _toy()
    imp = get_model("ridge", {"alpha": 1e-6}).fit(X, y).feature_importance()
    assert list(imp.index) == ["a", "b", "c"]
    assert np.isclose(imp["a"], 2.0, atol=0.05)
    assert np.isclose(imp["b"], -1.0, atol=0.05)


def test_momentum_rule_has_no_importance():
    X, y = _toy()
    assert get_model("momentum_rule", {"feature": "a"}).fit(X, y).feature_importance() is None


def test_lgbm_best_iteration_and_gain_follow_early_stopping():
    X, y = _toy()
    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "n_estimators": 300,
        "early_stopping_rounds": 10,
        "verbose": -1,
        "seed": 0,
        "deterministic": True,
        "num_threads": 1,
    }
    m = get_model("lgbm", params).fit(X[:400], y[:400], X[400:], y[400:])
    assert 1 <= m.best_iteration <= 300
    imp = m.feature_importance()
    assert imp.name == "gain" and list(imp.index) == ["a", "b", "c"]
    assert imp["a"] > imp["c"] and imp["b"] > imp["c"]

    no_valid = get_model("lgbm", {**params, "n_estimators": 20}).fit(X, y)
    assert no_valid.best_iteration == 20


def test_walkforward_collects_per_fold_diagnostics(panel, cfg):
    cfg["model"]["name"] = "ridge"
    cfg["uncertainty"]["method"] = "none"
    X, y = build_features(panel, cfg), make_label(panel, cfg)
    diagnostics: list[dict] = []
    preds = run_walkforward(X, y, cfg, log=lambda *_: None, diagnostics=diagnostics)
    assert [d["fold"] for d in diagnostics] == sorted(preds["fold"].unique())
    for d in diagnostics:
        assert d["n_train"] > 0 and d["n_valid"] > 0 and d["n_test"] > 0
        assert d["best_iteration"] is None
        assert list(d["importance"].index) == list(X.columns)
