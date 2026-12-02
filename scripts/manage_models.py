"""List registered model versions, promote / roll back, or mirror them to MLflow.

Examples::

    python scripts/manage_models.py list
    python scripts/manage_models.py promote v20261113-141500
    python scripts/manage_models.py sync-mlflow      # copy existing versions into MLflow
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.config import load_config, resolve_path
from src.exceptions import FraudDetectionError
from src.models.registry import list_versions, load_model_version, promote_version
from src.models.tracking import log_model_version, mlflow_settings, promote_in_mlflow


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Show all versions")
    promote = sub.add_parser("promote", help="Make a version the production model")
    promote.add_argument("version")
    sub.add_parser("sync-mlflow", help="Log every version in models/ to MLflow (skips ones already there)")
    args = parser.parse_args()

    config = load_config()
    models_dir = resolve_path(config["paths"]["models_dir"])

    try:
        if args.command == "promote":
            promote_version(models_dir, args.version)
            promote_in_mlflow(config, args.version)  # keeps MLflow's alias in step, if enabled
            print(f"Production model is now {args.version}. Restart the API to load it.")
            return 0

        if args.command == "sync-mlflow":
            return sync_mlflow(config, models_dir)

        registry = list_versions(models_dir)
        if not registry["versions"]:
            print("No models registered yet. Run: python scripts/train.py")
            return 0
        for version, info in sorted(registry["versions"].items()):
            marker = "  <- production" if version == registry["production"] else ""
            auprc = info.get("test_auprc")
            auprc_text = f"{auprc:.4f}" if auprc is not None else "n/a"
            print(f"{version}  created {info['created_at']}  test AUPRC {auprc_text}{marker}")
        return 0
    except FraudDetectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def sync_mlflow(config, models_dir) -> int:
    """Mirror models/ into MLflow, oldest first; production gets the alias."""
    if mlflow_settings(config) is None:
        print("MLflow tracking is disabled in configs/config.yaml (tracking.mlflow.enabled).")
        return 1
    try:
        from mlflow.tracking import MlflowClient

        from src.models.tracking import resolve_tracking_uri
    except ImportError:
        print("mlflow is not installed. Run: pip install -r requirements-tracking.txt", file=sys.stderr)
        return 1

    settings = config["tracking"]["mlflow"]
    client = MlflowClient(tracking_uri=resolve_tracking_uri(settings["tracking_uri"]))
    try:
        existing = {
            v.tags.get("model_version")
            for v in client.search_model_versions(f"name = '{settings['registered_model_name']}'")
        }
    except Exception:
        existing = set()

    registry = list_versions(models_dir)
    added = 0
    for version in sorted(registry["versions"]):
        if version in existing:
            print(f"{version}: already in MLflow")
            continue
        pipeline, _, metadata = load_model_version(models_dir, version)
        result = log_model_version(pipeline, metadata, config,
                                   promoted=(version == registry["production"]))
        if result is None:
            print(f"{version}: FAILED (see the warning above)")
            return 1
        added += 1
        print(f"{version}: logged as {result['registered_model']} version {result['registered_version']}")
    if registry["production"] and registry["production"] in existing:
        promote_in_mlflow(config, registry["production"])
    print(f"Done: {added} version(s) added. Browse with: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    return 0


if __name__ == "__main__":
    sys.exit(main())
