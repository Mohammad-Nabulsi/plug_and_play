"""Batch inference helpers."""

from __future__ import annotations

from pathlib import Path

import joblib

from .data import load_table, save_table


def run_inference(model_path: str, dataset: str, output_path: str, id_column: str | None = None) -> None:
    """Load a saved model pipeline, predict rows, and save predictions."""
    model = joblib.load(model_path)
    X = load_table(dataset)
    pred = model.predict(X)
    if id_column and id_column in X.columns:
        out = X[[id_column]].copy()
    else:
        out = X.copy()
    out["prediction"] = pred
    save_table(out, Path(output_path))

