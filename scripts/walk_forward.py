"""Run walk-forward validation and save the per-fold results.

Example::

    python scripts/walk_forward.py
    python scripts/walk_forward.py --feature-set engineered

Output: reports/walk_forward_<feature_set>.csv
"""

from __future__ import annotations

import argparse
import logging
import sys

import _bootstrap  # noqa: F401

from src.config import load_config, resolve_path
from src.data.loader import load_raw_data
from src.exceptions import FraudDetectionError
from src.logging_config import setup_logging
from src.models.validation import run_walk_forward

logger = logging.getLogger("walk_forward")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", help="Path to a config YAML")
    parser.add_argument("--data", help="Path to the transactions CSV (overrides config)")
    parser.add_argument("--feature-set", help="Feature set to evaluate (default: config)")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["logging"]["level"],
                  resolve_path(config["paths"]["logs_dir"]) / "training.log")

    try:
        df = load_raw_data(resolve_path(args.data or config["data"]["raw_path"]))
        # The final test period is never used for validation.
        df = df.loc[df[config["data"]["time_column"]] <= config["split"]["val_end_step"]]
        results = run_walk_forward(df, config, feature_set=args.feature_set)
    except FraudDetectionError as exc:
        logger.error("Walk-forward validation failed: %s", exc)
        return 1

    feature_set = args.feature_set or config["features"]["active_set"]
    report_dir = resolve_path(config["paths"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    output = report_dir / f"walk_forward_{feature_set}.csv"
    results.to_csv(output, index=False)

    print(results.round(4).to_string(index=False))
    print(f"\nSaved: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
