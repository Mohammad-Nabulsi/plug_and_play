"""Model factory functions for common Kaggle-style baselines."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR


def build_model(model_name: str, task: str, **params: Any):
    """Build a model by name.

    Supported names:
      classification: logistic_regression, svm, random_forest, gradient_boosting, ann_sklearn, xgboost
      regression: linear_regression, ridge, svm, random_forest, gradient_boosting, ann_sklearn, xgboost
    """
    model_name = model_name.lower()
    task = task.lower()
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression")

    if model_name in {"logreg", "logistic", "logistic_regression"}:
        if task != "classification":
            raise ValueError("Logistic regression is only valid for classification.")
        defaults = {"max_iter": 1000, "n_jobs": None}
        defaults.update(params)
        return LogisticRegression(**defaults)

    if model_name == "linear_regression":
        if task != "regression":
            raise ValueError("Linear regression is only valid for regression.")
        return LinearRegression(**params)

    if model_name == "ridge":
        if task != "regression":
            raise ValueError("Ridge is only valid for regression.")
        defaults = {"alpha": 1.0}
        defaults.update(params)
        return Ridge(**defaults)

    if model_name in {"svm", "svc", "svr"}:
        defaults = {"C": 1.0, "kernel": "rbf"}
        defaults.update(params)
        return SVC(**defaults) if task == "classification" else SVR(**defaults)

    if model_name == "random_forest":
        defaults = {"n_estimators": 300, "random_state": 42, "n_jobs": -1}
        defaults.update(params)
        return RandomForestClassifier(**defaults) if task == "classification" else RandomForestRegressor(**defaults)

    if model_name == "gradient_boosting":
        defaults = {"random_state": 42}
        defaults.update(params)
        return GradientBoostingClassifier(**defaults) if task == "classification" else GradientBoostingRegressor(**defaults)

    if model_name in {"ann", "ann_sklearn", "mlp"}:
        defaults = {"hidden_layer_sizes": (128, 64), "activation": "relu", "max_iter": 500, "random_state": 42}
        defaults.update(params)
        return MLPClassifier(**defaults) if task == "classification" else MLPRegressor(**defaults)

    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:
            raise ImportError("Install xgboost to use model_name='xgboost'.") from exc
        defaults = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.9, "colsample_bytree": 0.9, "random_state": 42}
        defaults.update(params)
        return XGBClassifier(**defaults) if task == "classification" else XGBRegressor(**defaults)

    raise ValueError(f"Unknown model_name: {model_name}")

