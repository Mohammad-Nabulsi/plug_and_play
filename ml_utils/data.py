"""Data loading and target handling helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a CSV, parquet, or Excel table based on the file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported dataset format: {suffix}. Use csv/parquet/xlsx.")


def split_xy(df: pd.DataFrame, target: Optional[str]) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Split a DataFrame into X and y; returns y=None when no target is supplied."""
    if not target:
        return df.copy(), None
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' was not found in columns: {list(df.columns)}")
    return df.drop(columns=[target]), df[target]


def save_table(df: pd.DataFrame, path: str | Path) -> None:
    """Save a table to CSV or parquet and create parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)

