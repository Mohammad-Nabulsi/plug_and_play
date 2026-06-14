"""Preprocessing utilities for mixed numerical/categorical tabular data."""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler


def infer_feature_types(
    X: pd.DataFrame,
    categorical: Optional[Iterable[str]] = None,
    numerical: Optional[Iterable[str]] = None,
) -> tuple[list[str], list[str]]:
    """Infer categorical and numerical columns, allowing explicit overrides."""
    if categorical is not None:
        cat_cols = list(categorical)
    else:
        cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if numerical is not None:
        num_cols = list(numerical)
    else:
        num_cols = [c for c in X.columns if c not in cat_cols]

    missing = set(cat_cols + num_cols) - set(X.columns)
    if missing:
        raise KeyError(f"Columns not found in input data: {sorted(missing)}")
    return cat_cols, num_cols


def build_preprocessor(
    X: pd.DataFrame,
    categorical: Optional[Iterable[str]] = None,
    numerical: Optional[Iterable[str]] = None,
    categorical_strategy: str = "onehot",
    scale: str = "standard",
) -> ColumnTransformer:
    """Create a ColumnTransformer with imputation, encoding, and scaling.

    Args:
        X: Feature DataFrame used to infer column types.
        categorical: Optional categorical column names.
        numerical: Optional numerical column names.
        categorical_strategy: "onehot", "ordinal", or "passthrough".
        scale: "standard", "minmax", or "none".
    """
    cat_cols, num_cols = infer_feature_types(X, categorical, numerical)

    if scale == "standard":
        scaler = StandardScaler()
    elif scale == "minmax":
        scaler = MinMaxScaler()
    elif scale == "none":
        scaler = "passthrough"
    else:
        raise ValueError("scale must be one of: standard, minmax, none")

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", scaler),
        ]
    )

    if categorical_strategy == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif categorical_strategy == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif categorical_strategy == "passthrough":
        encoder = "passthrough"
    else:
        raise ValueError("categorical_strategy must be one of: onehot, ordinal, passthrough")

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
            ("encoder", encoder),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
