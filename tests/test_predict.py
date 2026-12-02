"""The prediction function: output contract, validation, consistency."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.exceptions import (
    EmptyInputError,
    InvalidInputTypeError,
    InvalidValueError,
    MissingColumnsError,
    MissingValuesError,
    UnsupportedTransactionTypeError,
)
from src.inference.predict import load_model_bundle, predict_fraud

OUTPUT_COLUMNS = [
    "fraud_probability", "predicted_fraud", "prediction",
    "decision_threshold", "model_version", "prediction_timestamp",
]


def test_output_structure(bundle, valid_transactions):
    results = predict_fraud(valid_transactions, bundle)

    assert list(results.columns) == list(valid_transactions.columns) + OUTPUT_COLUMNS
    assert len(results) == len(valid_transactions)
    assert results["fraud_probability"].between(0, 1).all()
    assert set(results["predicted_fraud"]) <= {0, 1}
    assert set(results["prediction"]) <= {"Likely Legitimate", "Potential Fraud"}
    assert (results["decision_threshold"] == bundle.threshold).all()
    assert (results["model_version"] == bundle.version).all()
    datetime.fromisoformat(results["prediction_timestamp"].iloc[0])  # parseable


def test_classification_follows_saved_threshold(bundle, valid_transactions):
    results = predict_fraud(valid_transactions, bundle)
    expected = (results["fraud_probability"] >= bundle.threshold).astype(int)
    assert (results["predicted_fraud"] == expected).all()
    assert (results["prediction"] == expected.map(
        {0: "Likely Legitimate", 1: "Potential Fraud"})).all()


def test_single_transaction(bundle, valid_transactions):
    results = predict_fraud(valid_transactions.iloc[[0]], bundle)
    assert len(results) == 1


def test_batch_matches_row_by_row(bundle, valid_transactions):
    batch = predict_fraud(valid_transactions, bundle)["fraud_probability"].to_numpy()
    singles = np.array([
        predict_fraud(valid_transactions.iloc[[i]], bundle)["fraud_probability"].iloc[0]
        for i in range(len(valid_transactions))
    ])
    np.testing.assert_allclose(batch, singles)


def test_input_not_modified_and_extra_columns_kept(bundle, valid_transactions):
    df = valid_transactions.assign(transaction_id=[f"t{i}" for i in range(5)])
    before = df.copy(deep=True)
    results = predict_fraud(df, bundle)
    pd.testing.assert_frame_equal(df, before)
    assert results["transaction_id"].tolist() == before["transaction_id"].tolist()


def test_column_order_and_index_do_not_matter(bundle, valid_transactions):
    base = predict_fraud(valid_transactions, bundle)["fraud_probability"]
    shuffled_cols = valid_transactions[valid_transactions.columns[::-1]]
    reindexed = valid_transactions.set_axis([10, 20, 30, 40, 50])
    np.testing.assert_allclose(
        base, predict_fraud(shuffled_cols, bundle)["fraud_probability"])
    np.testing.assert_allclose(
        base, predict_fraud(reindexed, bundle)["fraud_probability"])


def test_predictions_consistent_across_reloads(config, bundle, valid_transactions):
    """Loading the saved model again gives exactly the same predictions."""
    first = predict_fraud(valid_transactions, bundle)
    second = predict_fraud(valid_transactions, load_model_bundle(bundle.version, config=config))
    np.testing.assert_array_equal(
        first["fraud_probability"].to_numpy(), second["fraud_probability"].to_numpy())
    assert first["predicted_fraud"].tolist() == second["predicted_fraud"].tolist()


def test_account_emptying_transfer_scores_higher_than_small_payment(bundle):
    """Sanity check of learned behaviour on the synthetic fixture data."""
    df = pd.DataFrame({
        "step": [300, 300],
        "type": ["TRANSFER", "PAYMENT"],
        "amount": [800000.0, 900.0],
        "oldbalanceOrg": [800000.0, 25000.0],
        "oldbalanceDest": [0.0, 0.0],
    })
    scores = predict_fraud(df, bundle)["fraud_probability"]
    assert scores.iloc[0] > scores.iloc[1]


def test_warnings_are_returned_on_request(bundle, valid_transactions):
    valid_transactions.loc[0, "amount"] = 0.0
    results, warnings = predict_fraud(valid_transactions, bundle, return_warnings=True)
    assert len(results) == 5
    assert any("zero amount" in w for w in warnings)


# ------------------------------------------------------ invalid inputs ----
def test_missing_column(bundle, valid_transactions):
    with pytest.raises(MissingColumnsError, match="amount"):
        predict_fraud(valid_transactions.drop(columns="amount"), bundle)


def test_unsupported_transaction_type(bundle, valid_transactions):
    valid_transactions.loc[0, "type"] = "WITHDRAWAL"
    with pytest.raises(UnsupportedTransactionTypeError):
        predict_fraud(valid_transactions, bundle)


def test_missing_values(bundle, valid_transactions):
    valid_transactions.loc[0, "oldbalanceDest"] = np.nan
    with pytest.raises(MissingValuesError):
        predict_fraud(valid_transactions, bundle)


def test_invalid_numeric_values(bundle, valid_transactions):
    valid_transactions.loc[0, "amount"] = np.inf
    with pytest.raises(InvalidValueError):
        predict_fraud(valid_transactions, bundle)


def test_empty_input(bundle, valid_transactions):
    with pytest.raises(EmptyInputError):
        predict_fraud(valid_transactions.iloc[0:0], bundle)


def test_non_dataframe_input(bundle):
    with pytest.raises(InvalidInputTypeError):
        predict_fraud({"step": 1}, bundle)


def test_validation_errors_are_value_errors(bundle, valid_transactions):
    with pytest.raises(ValueError):
        predict_fraud(valid_transactions.drop(columns="type"), bundle)
