"""Baseline bắt buộc trong luận văn: luật momentum và hồi quy tuyến tính."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .base import BaseModel


class MomentumRule(BaseModel):
    def __init__(self, feature: str = "mom_12_1"):
        self.feature = feature

    def fit(self, X, y, X_val=None, y_val=None):
        return self

    def predict(self, X) -> np.ndarray:
        return X[self.feature].fillna(0).to_numpy()


class RidgeModel(BaseModel):
    def __init__(self, alpha: float = 1.0):
        self.m = Ridge(alpha=alpha)
        self.features: list[str] | None = None

    def fit(self, X, y, X_val=None, y_val=None):
        self.features = list(X.columns)
        self.m.fit(X.fillna(0), y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.m.predict(X.fillna(0))

    def feature_importance(self) -> pd.Series:
        """Hệ số hồi quy (có dấu). Feature đã rank cùng thang nên hệ số so sánh được."""
        if self.features is None:
            raise RuntimeError("Mô hình chưa được fit")
        return pd.Series(self.m.coef_, index=self.features, name="coef")
