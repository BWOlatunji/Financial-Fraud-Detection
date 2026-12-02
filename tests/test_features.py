"""Feature engineering and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import numeric_features
from src.features.engineering import ENGINEERED_COLUMNS, add_engineered_features
from src.features.preprocessing import build_preprocessor
from src.models.train import with_overrides

POST_TRANSACTION_COLUMNS = {"newbalanceOrig", "newbalanceDest", "isFraud", "isFlaggedFraud"}


def test_engineered_features_values():
    X = pd.DataFrame({
        "step": [1, 24, 25, 743],
        "type": ["TRANSFER"] * 4,
        "amount": [100.0, 50.0, 200.0, 0.0],
        "oldbalanceOrg": [100.0, 200.0, 0.0, 0.0],
        "oldbalanceDest": [0.0, 10.0, 0.0, 5.0],
    })
    out = add_engineered_features(X)

    assert out["hour_of_day"].tolist() == [1.0, 0.0, 1.0, 23.0]
    assert out["amount_to_orig_balance"].tolist() == [1.0, 0.25, 10.0, 0.0]
    assert out["drains_orig_account"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert out["amount_exceeds_orig_balance"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert out["dest_balance_is_zero"].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_engineering_does_not_modify_input(valid_transactions):
    before = valid_transactions.copy(deep=True)
    out = add_engineered_features(valid_transactions)
    pd.testing.assert_frame_equal(valid_transactions, before)
    assert set(ENGINEERED_COLUMNS) <= set(out.columns)
    assert np.isfinite(out[ENGINEERED_COLUMNS].to_numpy()).all()


def test_no_feature_set_uses_post_transaction_information(base_config):
    """Leakage guard: fails if someone adds a post-transaction column."""
    available = set(base_config["features"]["required_inputs"]) | set(ENGINEERED_COLUMNS)
    assert not POST_TRANSACTION_COLUMNS & set(base_config["features"]["required_inputs"])
    for name, columns in base_config["features"]["sets"].items():
        assert set(columns) <= available, f"feature set {name!r} uses unavailable columns"


def test_preprocessor_output_columns_are_fixed(base_config, valid_transactions):
    preprocessor = build_preprocessor(with_overrides(base_config, feature_set="raw"))
    # Fit on data containing only two of the five transaction types.
    subset = valid_transactions.iloc[:2]
    transformed = preprocessor.fit_transform(add_engineered_features(subset))

    names = list(preprocessor.get_feature_names_out())
    assert names == [
        "step", "amount", "oldbalanceOrg", "oldbalanceDest",
        "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
    ]
    assert transformed.shape == (2, 9)
    # Each row has exactly one transaction-type indicator set.
    assert (transformed[:, 4:].sum(axis=1) == 1).all()


def test_engineered_feature_set_is_selectable(base_config, valid_transactions):
    cfg = with_overrides(base_config, feature_set="engineered")
    preprocessor = build_preprocessor(cfg)
    transformed = preprocessor.fit_transform(add_engineered_features(valid_transactions))
    assert "step" not in preprocessor.get_feature_names_out()
    assert transformed.shape[1] == len(numeric_features(cfg)) + 5
