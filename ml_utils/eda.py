"""Lightweight EDA report generation for tabular datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import load_table


def create_eda_report(dataset: str, output_dir: str, target: str | None = None) -> dict:
    """Create CSV/JSON EDA artifacts that work for most tabular datasets."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df = load_table(dataset)

    summary = {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "target": target,
        "missing_values": df.isna().sum().sort_values(ascending=False).to_dict(),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df.describe(include="all").transpose().to_csv(output_path / "describe.csv")
    df.isna().mean().sort_values(ascending=False).rename("missing_rate").to_csv(output_path / "missing_rates.csv")

    numeric = df.select_dtypes(include="number")
    if len(numeric.columns) > 1:
        numeric.corr(numeric_only=True).to_csv(output_path / "correlations.csv")
    if target and target in df.columns:
        df[target].value_counts(dropna=False).head(50).rename("count").to_csv(output_path / "target_distribution.csv")
    return summary

