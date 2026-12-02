"""Shared fixtures.

Tests never need the Kaggle file: they train a small model on synthetic,
PaySim-shaped data and write artifacts to a temporary directory. A decision
tree is used by default so the suite is fast and deterministic; XGBoost has
its own tests in ``test_model.py``.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.data.synthetic import generate_synthetic_transactions  # noqa: E402
from src.inference.predict import load_model_bundle  # noqa: E402
from src.models.train import run_training  # noqa: E402


@pytest.fixture(scope="session")
def base_config() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    return generate_synthetic_transactions(n_legit=8_000, fraud_per_step=0.6, seed=7)


@pytest.fixture(scope="session")
def config(base_config, tmp_path_factory) -> dict:
    """Project config pointed at temporary folders, with a fast model."""
    workdir = tmp_path_factory.mktemp("artifacts")
    cfg = copy.deepcopy(base_config)
    cfg["model"]["type"] = "decision_tree"
    # Never write to the project's real MLflow database from tests.
    cfg.setdefault("tracking", {}).setdefault("mlflow", {})["enabled"] = False
    cfg["paths"] = {
        "models_dir": str(workdir / "models"),
        "reports_dir": str(workdir / "reports"),
        "logs_dir": str(workdir / "logs"),
    }
    return cfg


@pytest.fixture(scope="session")
def training_result(config, sample_df) -> dict:
    return run_training(config, df=sample_df)


@pytest.fixture(scope="session")
def bundle(config, training_result):
    return load_model_bundle(config=config)


@pytest.fixture
def valid_transactions() -> pd.DataFrame:
    return pd.DataFrame({
        "step": [700, 700, 701, 702, 703],
        "type": ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
        "amount": [500000.0, 250000.0, 15000.0, 2000.0, 750.0],
        "oldbalanceOrg": [500000.0, 250000.0, 20000.0, 100.0, 5000.0],
        "oldbalanceDest": [0.0, 100000.0, 0.0, 30000.0, 200000.0],
    })


ALLOWED_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
