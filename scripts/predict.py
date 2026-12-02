"""Score a CSV of transactions with a registered model.

Examples::

    python scripts/predict.py --input new_transactions.csv --output scored.csv
    python scripts/predict.py --input new.csv --output scored.csv --version v20261113-141500

The input needs the columns step, type, amount, oldbalanceOrg, oldbalanceDest.
"""

from __future__ import annotations

import argparse
import logging
import sys

import _bootstrap  # noqa: F401
import pandas as pd

from src.config import load_config, resolve_path
from src.exceptions import FraudDetectionError
from src.inference.predict import load_model_bundle, predict_fraud
from src.logging_config import setup_logging

logger = logging.getLogger("predict")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="CSV of transactions to score")
    parser.add_argument("--output", required=True, help="Where to write the scored CSV")
    parser.add_argument("--version", help="Model version (default: production)")
    parser.add_argument("--config", help="Path to a config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["logging"]["level"],
                  resolve_path(config["paths"]["logs_dir"]) / "prediction.log")

    try:
        bundle = load_model_bundle(args.version, config=config)
        transactions = pd.read_csv(args.input)
        results = predict_fraud(transactions, bundle)
    except (FraudDetectionError, OSError, pd.errors.ParserError) as exc:
        logger.error("Prediction failed: %s", exc)
        return 1

    results.to_csv(args.output, index=False)
    flagged = int(results["predicted_fraud"].sum())
    print(f"Scored {len(results)} transactions with model {bundle.version}; "
          f"{flagged} flagged as potential fraud. Output: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
