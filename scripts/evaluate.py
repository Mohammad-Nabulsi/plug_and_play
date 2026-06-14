"""Evaluate stored prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.data import load_table
from ml_utils.evaluation import evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a file containing truth and prediction columns.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--prediction-column", default="prediction")
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    df = load_table(args.predictions)
    metrics = evaluate_predictions(df[args.target], df[args.prediction_column], args.task)
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

