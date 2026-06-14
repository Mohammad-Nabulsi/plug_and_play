"""Run inference with a saved model.joblib or best_model.joblib."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.inference import run_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate predictions and save them to CSV/parquet.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--id-column", default=None)
    args = parser.parse_args()
    run_inference(args.model_path, args.dataset, args.output_path, args.id_column)


if __name__ == "__main__":
    main()

