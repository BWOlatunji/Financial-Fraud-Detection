"""Validation of transactions arriving for prediction.

Two kinds of problem are kept apart, as the review asked:

* **Invalid input** -> an exception. The record cannot be scored
  (missing field, text in a numeric field, infinite value, negative amount).
* **Valid but unusual** -> a warning string. The record is scored, and the
  caller is told it lies outside what the model saw in training
  (e.g. an amount larger than any training amount).

Error messages name the column and the row *positions* involved, never the
values, so they are safe to log.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.exceptions import (
    EmptyInputError,
    InvalidInputTypeError,
    InvalidValueError,
    MissingColumnsError,
    MissingValuesError,
    UnsupportedTransactionTypeError,
)

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
NUMERIC_COLUMNS = ["step", "amount", "oldbalanceOrg", "oldbalanceDest"]
BALANCE_COLUMNS = ["oldbalanceOrg", "oldbalanceDest"]


def _positions(mask: pd.Series | np.ndarray, limit: int = 5) -> str:
    """Human-readable list of the first few offending row positions."""
    idx = np.flatnonzero(np.asarray(mask))
    shown = ", ".join(str(i) for i in idx[:limit])
    extra = f" (+{len(idx) - limit} more)" if len(idx) > limit else ""
    return f"row position(s) {shown}{extra}"


def validate_transactions(
    transactions: pd.DataFrame,
    allowed_types: Sequence[str],
    *,
    allow_negative_balances: bool = False,
    max_rows: int | None = None,
    training_ranges: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Check new transactions and return a clean copy ready for the pipeline.

    Args:
        transactions: One row per transaction. Must contain the columns in
            ``REQUIRED_COLUMNS``; extra columns are ignored.
        allowed_types: Transaction types the model was trained on.
        allow_negative_balances: Whether overdrawn balances are legitimate
            under the business rules. Default False (PaySim has none).
        max_rows: Reject batches larger than this.
        training_ranges: ``{column: {"min": .., "max": ..}}`` observed in
            training; used only to produce warnings.

    Returns:
        (clean, warnings): ``clean`` holds only the required columns with
        numeric dtypes and the original index; ``warnings`` lists unusual
        but valid conditions.

    Raises:
        InvalidInputTypeError: input is not a DataFrame.
        EmptyInputError: no rows.
        MissingColumnsError: a required column is absent.
        MissingValuesError: null / blank value in a required column.
        UnsupportedTransactionTypeError: unknown transaction type.
        InvalidValueError: non-numeric, infinite or out-of-range value,
            or too many rows.
    """
    if not isinstance(transactions, pd.DataFrame):
        raise InvalidInputTypeError(
            f"Expected a pandas DataFrame, got {type(transactions).__name__}."
        )

    if len(transactions) == 0:
        raise EmptyInputError("Input contains no transaction records.")

    if max_rows is not None and len(transactions) > max_rows:
        raise InvalidValueError(
            f"Batch of {len(transactions)} rows exceeds the limit of {max_rows}."
        )

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in transactions.columns]
    if missing_cols:
        raise MissingColumnsError(f"Missing required columns: {missing_cols}")

    data = transactions[REQUIRED_COLUMNS].copy()

    # ---- transaction type -------------------------------------------------
    type_null = data["type"].isna()
    if type_null.any():
        raise MissingValuesError(
            f"Column 'type' has missing values at {_positions(type_null)}."
        )

    type_as_text = data["type"].astype(str)
    type_blank = type_as_text.str.strip() == ""
    if type_blank.any():
        raise MissingValuesError(
            f"Column 'type' is blank at {_positions(type_blank)}."
        )

    unknown = sorted(set(type_as_text.unique()) - set(allowed_types))
    if unknown:
        raise UnsupportedTransactionTypeError(
            f"Unsupported transaction types: {unknown}. "
            f"Supported types: {sorted(allowed_types)}."
        )
    data["type"] = type_as_text

    # ---- numeric columns --------------------------------------------------
    for column in NUMERIC_COLUMNS:
        original = data[column]
        null_mask = original.isna()
        if null_mask.any():
            raise MissingValuesError(
                f"Column '{column}' has missing values at {_positions(null_mask)}."
            )

        if original.dtype == bool:
            raise InvalidValueError(f"Column '{column}' must be numeric, got boolean.")

        numeric = pd.to_numeric(original, errors="coerce")
        bad = numeric.isna()
        if bad.any():
            raise InvalidValueError(
                f"Column '{column}' has non-numeric values at {_positions(bad)}."
            )

        numeric = numeric.astype("float64")
        infinite = ~np.isfinite(numeric)
        if infinite.any():
            raise InvalidValueError(
                f"Column '{column}' has infinite values at {_positions(infinite)}."
            )
        data[column] = numeric

    # ---- valid ranges -----------------------------------------------------
    bad_step = (data["step"] < 1) | (data["step"] != np.floor(data["step"]))
    if bad_step.any():
        raise InvalidValueError(
            f"Column 'step' must be a whole number >= 1; invalid at {_positions(bad_step)}."
        )

    negative_amount = data["amount"] < 0
    if negative_amount.any():
        raise InvalidValueError(
            f"Column 'amount' must be >= 0; negative at {_positions(negative_amount)}."
        )

    if not allow_negative_balances:
        for column in BALANCE_COLUMNS:
            negative = data[column] < 0
            if negative.any():
                raise InvalidValueError(
                    f"Column '{column}' must be >= 0; negative at {_positions(negative)}. "
                    "If overdrawn balances are valid for your business, set "
                    "validation.allow_negative_balances: true in the config."
                )

    data["step"] = data["step"].astype("int64")

    # ---- unusual but valid ------------------------------------------------
    warnings: list[str] = []
    zero_amount = int((data["amount"] == 0).sum())
    if zero_amount:
        warnings.append(f"{zero_amount} transaction(s) have a zero amount.")

    for column, limits in (training_ranges or {}).items():
        if column not in data.columns or column == "step":
            continue
        above = int((data[column] > limits["max"]).sum())
        if above:
            warnings.append(
                f"{above} transaction(s) have {column} above the training maximum; "
                "predictions there are extrapolations."
            )

    for message in warnings:
        logger.warning("Unusual input: %s", message)

    return data, warnings
