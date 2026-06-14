"""Create must-have EDA outputs for a tabular dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.eda import create_eda_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA CSV/JSON artifacts.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    print(json.dumps(create_eda_report(args.dataset, args.output_dir, args.target), indent=2))


if __name__ == "__main__":
    main()

