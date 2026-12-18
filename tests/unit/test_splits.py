import pandas as pd
import pytest

from vnqml.evaluation.splits import walk_forward


def test_folds_are_ordered_and_embargoed(panel, cfg):
    dates = panel.index.get_level_values("date").unique()
    folds = walk_forward(dates, cfg)
    assert len(folds) >= 2
    for f in folds:
        assert f.train[1] < f.valid[0] < f.valid[1] < f.test[0]
        gap = ((dates > f.valid[1]) & (dates < f.test[0])).sum()
        assert gap >= cfg["split"]["embargo_days"]
    assert all(a.test[0] < b.test[0] for a, b in zip(folds, folds[1:]))
    assert folds[0].test[0] == pd.Timestamp(cfg["split"]["test_start"])


def test_walk_forward_rejects_short_next_close_embargo(panel, cfg):
    cfg["split"]["embargo_days"] = cfg["label"]["horizon"]

    with pytest.raises(ValueError, match=r"embargo_days=5.*horizon \+ 1=6"):
        walk_forward(panel.index.get_level_values("date").unique(), cfg)
