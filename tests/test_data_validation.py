"""Input validation: every rejection reason, plus what must be accepted."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_raw_data, validate_training_data
from src.data.split import chronological_split, walk_forward_folds
from src.data.validation import validate_transactions
from src.exceptions import (
    DataError,
    EmptyInputError,
    InputValidationError,
    InvalidInputTypeError,
    InvalidValueError,
    MissingColumnsError,
    MissingValuesError,
    UnsupportedTransactionTypeError,
)

ALLOWED = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def test_valid_input_is_returned_clean(valid_transactions):
    clean, warnings = validate_transactions(valid_transactions, ALLOWED)
    assert list(clean.columns) == ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
    assert len(clean) == len(valid_transactions)
    assert clean.index.equals(valid_transactions.index)
    assert warnings == []


def test_input_is_not_modified(valid_transactions):
    before = valid_transactions.copy(deep=True)
    validate_transactions(valid_transactions, ALLOWED)
    pd.testing.assert_frame_equal(valid_transactions, before)


def test_numeric_strings_are_accepted(valid_transactions):
    df = valid_transactions.astype({"amount": str})
    clean, _ = validate_transactions(df, ALLOWED)
    assert clean["amount"].dtype == "float64"


def test_extra_columns_are_ignored(valid_transactions):
    df = valid_transactions.assign(nameOrig="C123", note="x")
    clean, _ = validate_transactions(df, ALLOWED)
    assert "nameOrig" not in clean.columns


@pytest.mark.parametrize("bad_input", [None, [], {"step": [1]}, "text", np.zeros((2, 5))])
def test_rejects_non_dataframe(bad_input):
    with pytest.raises(InvalidInputTypeError):
        validate_transactions(bad_input, ALLOWED)


def test_rejects_empty_dataframe(valid_transactions):
    with pytest.raises(EmptyInputError):
        validate_transactions(valid_transactions.iloc[0:0], ALLOWED)


@pytest.mark.parametrize("column", ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"])
def test_rejects_missing_column(valid_transactions, column):
    with pytest.raises(MissingColumnsError, match=column):
        validate_transactions(valid_transactions.drop(columns=column), ALLOWED)


def test_rejects_unsupported_type(valid_transactions):
    valid_transactions.loc[0, "type"] = "WITHDRAWAL"
    with pytest.raises(UnsupportedTransactionTypeError, match="WITHDRAWAL"):
        validate_transactions(valid_transactions, ALLOWED)


@pytest.mark.parametrize("value", [None, np.nan])
def test_rejects_missing_type(valid_transactions, value):
    df = valid_transactions.astype({"type": object})
    df.loc[1, "type"] = value
    with pytest.raises(MissingValuesError, match="type"):
        validate_transactions(df, ALLOWED)


@pytest.mark.parametrize("value", ["", "   "])
def test_rejects_blank_type(valid_transactions, value):
    valid_transactions.loc[1, "type"] = value
    with pytest.raises(MissingValuesError, match="blank"):
        validate_transactions(valid_transactions, ALLOWED)


@pytest.mark.parametrize("column", ["step", "amount", "oldbalanceOrg", "oldbalanceDest"])
def test_rejects_missing_numeric_value(valid_transactions, column):
    df = valid_transactions.astype({column: "float64"})
    df.loc[2, column] = np.nan
    with pytest.raises(MissingValuesError, match=column):
        validate_transactions(df, ALLOWED)


def test_rejects_non_numeric_value(valid_transactions):
    df = valid_transactions.astype({"amount": object})
    df.loc[0, "amount"] = "ten thousand"
    with pytest.raises(InvalidValueError, match="non-numeric"):
        validate_transactions(df, ALLOWED)


@pytest.mark.parametrize("value", [np.inf, -np.inf])
@pytest.mark.parametrize("column", ["amount", "oldbalanceOrg", "oldbalanceDest"])
def test_rejects_infinite_value(valid_transactions, column, value):
    valid_transactions.loc[0, column] = value
    with pytest.raises(InvalidValueError, match="infinite"):
        validate_transactions(valid_transactions, ALLOWED)


def test_rejects_negative_amount(valid_transactions):
    valid_transactions.loc[0, "amount"] = -1.0
    with pytest.raises(InvalidValueError, match="amount"):
        validate_transactions(valid_transactions, ALLOWED)


@pytest.mark.parametrize("step", [0, -5, 1.5])
def test_rejects_invalid_step(valid_transactions, step):
    df = valid_transactions.astype({"step": "float64"})
    df.loc[0, "step"] = step
    with pytest.raises(InvalidValueError, match="step"):
        validate_transactions(df, ALLOWED)


def test_negative_balance_is_a_business_rule(valid_transactions):
    valid_transactions.loc[0, "oldbalanceOrg"] = -50.0
    with pytest.raises(InvalidValueError, match="oldbalanceOrg"):
        validate_transactions(valid_transactions, ALLOWED)
    # ...but is accepted when the business says overdrafts are legitimate.
    clean, _ = validate_transactions(
        valid_transactions, ALLOWED, allow_negative_balances=True
    )
    assert clean.loc[0, "oldbalanceOrg"] == -50.0


def test_rejects_oversized_batch(valid_transactions):
    with pytest.raises(InvalidValueError, match="exceeds"):
        validate_transactions(valid_transactions, ALLOWED, max_rows=2)


def test_unusual_but_valid_values_warn_instead_of_failing(valid_transactions):
    valid_transactions.loc[0, "amount"] = 0.0
    valid_transactions.loc[1, "amount"] = 9e12
    clean, warnings = validate_transactions(
        valid_transactions, ALLOWED,
        training_ranges={"amount": {"min": 0.0, "max": 1e8}},
    )
    assert len(clean) == 5
    assert any("zero amount" in w for w in warnings)
    assert any("above the training maximum" in w for w in warnings)


def test_error_messages_do_not_leak_values(valid_transactions):
    valid_transactions.loc[0, "amount"] = -98765.43
    with pytest.raises(InvalidValueError) as excinfo:
        validate_transactions(valid_transactions, ALLOWED)
    assert "98765" not in str(excinfo.value)


def test_all_validation_errors_are_value_errors():
    # Backwards compatible with callers that catch ValueError.
    assert issubclass(InputValidationError, ValueError)


# ------------------------------------------------------- training data ----
def test_training_data_validation_accepts_sample(sample_df):
    validate_training_data(sample_df)


def test_training_data_validation_rejects_bad_target(sample_df):
    bad = sample_df.copy()
    bad.loc[bad.index[0], "isFraud"] = 2
    with pytest.raises(DataError, match="isFraud"):
        validate_training_data(bad)


def test_load_raw_data_missing_file(tmp_path):
    with pytest.raises(DataError, match="not found"):
        load_raw_data(tmp_path / "nope.csv")


def test_load_raw_data_round_trip(sample_df, tmp_path):
    path = tmp_path / "sample.csv"
    sample_df.to_csv(path, index=False)
    loaded = load_raw_data(path)
    assert len(loaded) == len(sample_df)
    assert "nameOrig" not in loaded.columns  # identifiers are not loaded by default


def test_load_raw_data_detects_truncated_file(sample_df, tmp_path):
    path = tmp_path / "truncated.csv"
    text = sample_df.head(50).to_csv(index=False)
    path.write_text(text[: text.rstrip().rfind(",") - 20], encoding="utf-8")
    with pytest.raises(DataError):
        load_raw_data(path)


# -------------------------------------------------------------- splits ----
def test_chronological_split_has_no_overlap(sample_df):
    train, val, test = chronological_split(sample_df, 520, 631)
    assert train["step"].max() <= 520
    assert val["step"].min() > 520 and val["step"].max() <= 631
    assert test["step"].min() > 631
    assert len(train) + len(val) + len(test) == len(sample_df)


def test_walk_forward_folds_train_only_on_the_past(sample_df):
    folds = [{"train_end": 200, "test_end": 300}, {"train_end": 300, "test_end": 400}]
    for fold, train, evaluation in walk_forward_folds(sample_df, folds):
        assert train["step"].max() <= fold["train_end"] < evaluation["step"].min()
        assert evaluation["step"].max() <= fold["test_end"]
