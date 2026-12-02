"""Batch monitoring: compare a file of recent transactions with the training data.

* Always reports input drift (PSI per feature).
* If the file has an ``isFraud`` column (labels that arrived later), also
  reports precision/recall against the model's recorded test metrics.

Example::

    python scripts/monitor.py --data recent_transactions.csv

Exit code 0 = ok, 2 = drift or performance alert (useful for schedulers).
Output: reports/monitoring_<timestamp>.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

import _bootstrap  # noqa: F401
import pandas as pd

from src.config import load_config, resolve_path
from src.exceptions import FraudDetectionError
from src.inference.predict import load_model_bundle, predict_fraud
from src.logging_config import setup_logging
from src.monitoring.drift import compare_performance, compute_drift_report

logger = logging.getLogger("monitor")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="CSV of recent transactions")
    parser.add_argument("--version", help="Model version (default: production)")
    parser.add_argument("--config", help="Path to a config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    monitoring = config["monitoring"]
    setup_logging(config["logging"]["level"],
                  resolve_path(config["paths"]["logs_dir"]) / "monitoring.log")

    try:
        bundle = load_model_bundle(args.version, config=config)
        recent = pd.read_csv(args.data)
        scored = predict_fraud(recent, bundle)
    except (FraudDetectionError, OSError, pd.errors.ParserError) as exc:
        logger.error("Monitoring run failed: %s", exc)
        return 1

    report = {
        "model_version": bundle.version,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alert_rate": float(scored["predicted_fraud"].mean()),
        "data_drift": compute_drift_report(
            scored, bundle.metadata["reference_profile"],
            warning=float(monitoring["psi_warning"]), alert=float(monitoring["psi_alert"]),
        ),
    }

    if "isFraud" in scored.columns:
        report["performance"] = compare_performance(
            scored["isFraud"], scored["fraud_probability"], bundle.threshold,
            bundle.metadata["metrics"]["test"], float(monitoring["metric_tolerance"]),
        )

    report_dir = resolve_path(config["paths"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = report_dir / f"monitoring_{stamp}.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"Model {bundle.version} | rows: {len(scored)} | alert rate: {report['alert_rate']:.4%}")
    print(f"Data drift: {report['data_drift']['overall_status']}")
    for name, item in report["data_drift"]["features"].items():
        print(f"  {name:<16} PSI={item['psi']:.4f}  {item['status']}")
    if "performance" in report:
        perf = report["performance"]
        print(f"Performance: {perf['status']} | precision {perf['current']['precision']:.4f} "
              f"(baseline {perf['baseline']['precision']:.4f}) | recall "
              f"{perf['current']['recall']:.4f} (baseline {perf['baseline']['recall']:.4f})")
    print(f"Saved: {output}")

    alert = report["data_drift"]["overall_status"] == "alert" or (
        report.get("performance", {}).get("status") == "alert"
    )
    return 2 if alert else 0


if __name__ == "__main__":
    sys.exit(main())
