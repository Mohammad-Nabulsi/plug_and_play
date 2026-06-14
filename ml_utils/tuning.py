"""Grid-search and cross-validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold, train_test_split
from sklearn.pipeline import Pipeline

from .data import load_table
from .models import build_model
from .preprocessing import build_preprocessor


def tune_pipeline(
    dataset: str,
    target: str,
    task: str,
    model_name: str,
    output_dir: str,
    param_grid: dict[str, list[Any]],
    scoring: str | None = None,
    cv: int = 5,
    val_size: float = 0.2,
    random_state: int = 42,
    categorical_strategy: str = "onehot",
    scale: str = "standard",
) -> dict[str, Any]:
    """Run GridSearchCV on a train split and report holdout validation score."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = load_table(dataset)
    X = df.drop(columns=[target])
    y = df[target]
    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state, stratify=stratify
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X_train, categorical_strategy=categorical_strategy, scale=scale)),
            ("model", build_model(model_name, task)),
        ]
    )

    prefixed_grid = {f"model__{k}" if not k.startswith("model__") else k: v for k, v in param_grid.items()}
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)
    search = GridSearchCV(pipeline, prefixed_grid, scoring=scoring, cv=splitter, n_jobs=-1, refit=True)
    search.fit(X_train, y_train)

    holdout_score = search.score(X_val, y_val)
    joblib.dump(search.best_estimator_, output_path / "best_model.joblib")
    result = {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "holdout_score": float(holdout_score),
        "scoring": scoring,
    }
    (output_path / "tuning_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

