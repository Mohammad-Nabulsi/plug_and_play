"""Run GridSearchCV on a train split, then evaluate the best model on validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.training import parse_json_dict
from ml_utils.tuning import tune_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter tuning with GridSearchCV.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--param-grid", required=True, help='JSON grid, e.g. "{\"n_estimators\": [100, 300]}"')
    parser.add_argument("--scoring", default=None, help="Examples: accuracy, f1_macro, neg_root_mean_squared_error, r2")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--categorical-strategy", choices=["onehot", "ordinal", "passthrough"], default="onehot")
    parser.add_argument("--scale", choices=["standard", "minmax", "none"], default="standard")
    args = parser.parse_args()
    result = tune_pipeline(
        dataset=args.dataset,
        target=args.target,
        task=args.task,
        model_name=args.model,
        output_dir=args.output_dir,
        param_grid=parse_json_dict(args.param_grid),
        scoring=args.scoring,
        cv=args.cv,
        val_size=args.val_size,
        categorical_strategy=args.categorical_strategy,
        scale=args.scale,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

