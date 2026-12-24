import pytest

from vnqml.config import load_config
from vnqml.models import get_model


def test_inherit_overrides_only_changed_keys():
    c = load_config("configs/experiments/E05_no_frictions.yaml")
    assert c["market"]["fee_buy"] == 0.0
    assert c["market"]["allow_short"] is False  # kế thừa từ base
    assert c["model"]["name"] == "lgbm"
    assert c["model"]["params"]["lgbm"]["n_estimators"] == 2000


def test_baseline_model_params_are_separate():
    momentum = load_config("configs/experiments/E00_baseline_momentum.yaml")
    ridge = load_config("configs/experiments/E00b_baseline_ridge.yaml")
    assert momentum["model"]["params"]["momentum_rule"] == {"feature": "mom_12_1"}
    assert ridge["model"]["params"]["ridge"] == {"alpha": 1.0}


@pytest.mark.parametrize("name", ["ridge", "momentum_rule"])
def test_baseline_models_reject_unknown_parameters(name):
    with pytest.raises(TypeError):
        get_model(name, {"unexpected": True})
