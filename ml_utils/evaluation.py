"""Evaluation metrics for classification and regression."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # Older scikit-learn fallback.
    root_mean_squared_error = None


def evaluate_predictions(y_true, y_pred, task: str) -> dict[str, Any]:
    """Compute useful metrics for a classification or regression task."""
    task = task.lower()
    if task == "classification":
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
    if task == "regression":
        rmse = root_mean_squared_error(y_true, y_pred) if root_mean_squared_error else mean_squared_error(y_true, y_pred) ** 0.5
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "mse": float(mean_squared_error(y_true, y_pred)),
            "rmse": float(rmse),
            "r2": float(r2_score(y_true, y_pred)),
            "mean_target": float(np.mean(y_true)),
        }
    raise ValueError("task must be classification or regression")
