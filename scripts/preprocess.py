"""Preprocess a dataset and save the transformed feature matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.data import load_table, save_table, split_xy
from ml_utils.preprocessing import build_preprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply imputation, encoding, and scaling to a dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--target", default=None)
    parser.add_argument("--categorical-strategy", choices=["onehot", "ordinal", "passthrough"], default="onehot")
    parser.add_argument("--scale", choices=["standard", "minmax", "none"], default="standard")
    args = parser.parse_args()

    df = load_table(args.dataset)
    X, y = split_xy(df, args.target)
    preprocessor = build_preprocessor(X, categorical_strategy=args.categorical_strategy, scale=args.scale)
    arr = preprocessor.fit_transform(X)
    columns = preprocessor.get_feature_names_out()
    out = pd.DataFrame(arr, columns=columns)
    if args.target:
        out[args.target] = y.values
    save_table(out, args.output_path)


if __name__ == "__main__":
    main()

