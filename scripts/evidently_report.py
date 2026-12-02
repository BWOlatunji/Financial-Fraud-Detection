"""Build an Evidently data-drift report (HTML) for recent transactions.

Reference = a sample of the training period from the raw dataset.
Current   = a CSV you pass with --current, or by default the test period
            (steps after split.val_end_step) as a demonstration.
Both are scored with the production model so drift in the model's output
is shown alongside drift in its inputs.

Examples::

    python scripts/evidently_report.py
    python scripts/evidently_report.py --current recent_transactions.csv

Needs: pip install -r requirements-tracking.txt
Output: reports/evidently_drift_<timestamp>.html
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

import _bootstrap  # noqa: F401
import pandas as pd

from src.config import load_config, resolve_path
from src.data.loader import load_raw_data
from src.exceptions import FraudDetectionError
from src.inference.predict import load_model_bundle, predict_fraud
from src.logging_config import setup_logging
from src.monitoring.evidently_report import build_drift_report, prepare_frame

logger = logging.getLogger("evidently_report")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--current", help="CSV of recent transactions (default: the test period)")
    parser.add_argument("--data", help="Raw dataset path (overrides config)")
    parser.add_argument("--reference-size", type=int, default=100_000,
                        help="Training-period rows sampled as the reference")
    parser.add_argument("--version", help="Model version used for scores (default: production)")
    parser.add_argument("--no-scores", action="store_true", help="Inputs only, no model scores")
    parser.add_argument("--config", help="Path to a config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["logging"]["level"],
                  resolve_path(config["paths"]["logs_dir"]) / "monitoring.log")
    seed = int(config["project"]["random_seed"])
    time_column = config["data"]["time_column"]

    try:
        raw = load_raw_data(resolve_path(args.data or config["data"]["raw_path"]))
        train = raw.loc[raw[time_column] <= config["split"]["train_end_step"]]
        reference = train.sample(n=min(args.reference_size, len(train)), random_state=seed)
        if args.current:
            current = pd.read_csv(args.current)
            label = args.current
        else:
            current = raw.loc[raw[time_column] > config["split"]["val_end_step"]]
            label = f"test period (steps > {config['split']['val_end_step']})"
        del raw

        bundle = None if args.no_scores else load_model_bundle(args.version, config=config)
        ref_scores = cur_scores = None
        if bundle is not None:
            ref_scores = predict_fraud(reference, bundle)["fraud_probability"]
            cur_scores = predict_fraud(current, bundle)["fraud_probability"]
    except (FraudDetectionError, OSError, pd.errors.ParserError) as exc:
        logger.error("Could not prepare the data: %s", exc)
        return 1

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = resolve_path(config["paths"]["reports_dir"]) / f"evidently_drift_{stamp}.html"
    try:
        summary = build_drift_report(
            prepare_frame(reference, ref_scores), prepare_frame(current, cur_scores), output
        )
    except ImportError:
        logger.error("Evidently is not installed. Run: pip install -r requirements-tracking.txt")
        return 1

    print(f"Reference: {len(reference):,} training-period rows | current: {len(current):,} rows ({label})")
    if bundle is not None:
        print(f"Model scores from version {bundle.version}")
    if "drifted_columns" in summary:
        print(f"Drifted columns: {summary['drifted_columns']} ({summary['drifted_share']:.0%})")
    print(f"Report: {summary['html']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
