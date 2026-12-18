"""Chuẩn hoá theo tiết diện (mỗi ngày): rank tâm 0 hoặc z-score."""

import pandas as pd


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(level="date")
    ranks = g.rank()
    counts = g.transform("count")
    return (ranks - (counts + 1) / 2) / counts


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(level="date")
    return (df - g.transform("mean")) / g.transform("std")
