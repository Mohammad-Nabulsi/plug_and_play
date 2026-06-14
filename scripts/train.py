"""Train a model on a CSV/parquet/xlsx dataset.

Example:
python scripts/train.py --dataset examples/mock_ames_10.csv --target SalePrice --task regression --model random_forest --output-dir outputs/rf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.training import parse_json_dict, train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a scikit-learn compatible model pipeline.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    parser.add_argument("--model", required=True, help="logistic_regression, svm, random_forest, xgboost, ann_sklearn, ridge, etc.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-params", default="{}", help='JSON model params, e.g. "{\"C\": 2.0}"')
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--categorical-strategy", choices=["onehot", "ordinal", "passthrough"], default="onehot")
    parser.add_argument("--scale", choices=["standard", "minmax", "none"], default="standard")
    args = parser.parse_args()
    result = train_pipeline(
        dataset=args.dataset,
        target=args.target,
        task=args.task,
        model_name=args.model,
        output_dir=args.output_dir,
        model_params=parse_json_dict(args.model_params),
        val_size=args.val_size,
        categorical_strategy=args.categorical_strategy,
        scale=args.scale,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

