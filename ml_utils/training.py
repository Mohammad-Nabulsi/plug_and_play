"""Training, validation, and model persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import load_table, save_table, split_xy
from .evaluation import evaluate_predictions
from .models import build_model
from .preprocessing import build_preprocessor


def parse_json_dict(value: str | None) -> dict[str, Any]:
    """Parse JSON, @json-file, or comma-separated key=value CLI input."""
    if not value:
        return {}
    if value.startswith("@"):
        value = Path(value[1:]).read_text(encoding="utf-8")

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = _parse_key_value_pairs(value)
    if not isinstance(parsed, dict):
        raise ValueError("JSON value must be an object, for example '{\"C\": 1.0}'.")
    return parsed


def _parse_key_value_pairs(value: str) -> dict[str, Any]:
    """Parse CLI-friendly strings such as n_estimators=100,max_depth=4."""
    result: dict[str, Any] = {}
    for part in value.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError("Expected JSON or comma-separated key=value pairs.")
        key, raw = part.split("=", 1)
        result[key.strip()] = _parse_scalar(raw.strip())
    return result


def _parse_scalar(value: str) -> Any:
    """Convert a string scalar into bool/int/float/list/string where possible."""
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def train_pipeline(
    dataset: str,
    target: str,
    task: str,
    model_name: str,
    output_dir: str,
    model_params: dict[str, Any] | None = None,
    val_size: float = 0.2,
    random_state: int = 42,
    categorical_strategy: str = "onehot",
    scale: str = "standard",
) -> dict[str, Any]:
    """Train a preprocessing + model pipeline and save artifacts."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = load_table(dataset)
    X, y = split_xy(df, target)
    stratify = y if task == "classification" and y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state, stratify=stratify
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X_train, categorical_strategy=categorical_strategy, scale=scale)),
            ("model", build_model(model_name, task, **(model_params or {}))),
        ]
    )
    pipe.fit(X_train, y_train)

    val_pred = pipe.predict(X_val)
    metrics = evaluate_predictions(y_val, val_pred, task)
    joblib.dump(pipe, output_path / "model.joblib")

    predictions = X_val.copy()
    predictions[target] = y_val.values
    predictions["prediction"] = val_pred
    save_table(predictions, output_path / "validation_predictions.csv")

    summary = {
        "dataset": dataset,
        "target": target,
        "task": task,
        "model_name": model_name,
        "model_params": model_params or {},
        "metrics": metrics,
    }
    (output_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
