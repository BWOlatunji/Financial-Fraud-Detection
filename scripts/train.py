"""Train, evaluate and register a new model version.

Examples::

    python scripts/train.py
    python scripts/train.py --data data/raw/my_file.csv
    python scripts/train.py --no-promote        # register without making it production
    python scripts/train.py --feature-set raw --no-promote   # train a candidate to compare

Outputs:
    models/<version>/model.joblib, metadata.json   and models/registry.json
    reports/<version>/metrics.json, threshold_analysis.csv
    logs/training.log
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import _bootstrap  # noqa: F401

from src.config import load_config, resolve_path
from src.exceptions import FraudDetectionError
from src.logging_config import setup_logging
from src.models.train import run_training, with_overrides

logger = logging.getLogger("train")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", help="Path to a config YAML (default: configs/config.yaml)")
    parser.add_argument("--data", help="Path to the transactions CSV (overrides config)")
    parser.add_argument("--feature-set", help="Feature set to train with (overrides config)")
    parser.add_argument("--no-promote", action="store_true",
                        help="Do not mark the new version as production")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.feature_set:
        config = with_overrides(config, feature_set=args.feature_set)
    setup_logging(config["logging"]["level"],
                  resolve_path(config["paths"]["logs_dir"]) / "training.log")

    try:
        result = run_training(config, args.data, promote=not args.no_promote)
    except FraudDetectionError as exc:
        logger.error("Training failed: %s", exc)
        return 1
    except Exception:
        logger.exception("Training failed with an unexpected error")
        return 1

    metadata = result["metadata"]
    report_dir = resolve_path(config["paths"]["reports_dir"]) / result["version"]
    report_dir.mkdir(parents=True, exist_ok=True)

    with (report_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_version": result["version"],
                "threshold": metadata["threshold"],
                "threshold_selection": metadata["threshold_selection"],
                "metrics": metadata["metrics"],
                "business_cost": metadata["business_cost"],
                "split": metadata["split"],
                "dataset": metadata["dataset"],
            },
            handle, indent=2, default=str,
        )
    result["threshold_table"].to_csv(report_dir / "threshold_analysis.csv", index=False)

    test = metadata["metrics"]["test"]
    print(f"\nModel version : {result['version']}")
    print(f"Feature set   : {metadata['feature_set']}")
    print(f"Threshold     : {metadata['threshold']:.6f}")
    print(f"Test AUPRC    : {test['auprc']:.4f}")
    print(f"Test ROC-AUC  : {test['roc_auc']:.4f}")
    print(f"Test precision: {test['precision']:.4f}")
    print(f"Test recall   : {test['recall']:.4f}")
    print(f"Value recall  : {test['value_recall']:.4f}  (share of fraud value caught)")
    print(f"Test F1       : {test['f1']:.4f}")
    print(f"Confusion     : TN={test['true_negatives']} FP={test['false_positives']} "
          f"FN={test['false_negatives']} TP={test['true_positives']}")
    print(f"Reports       : {report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
