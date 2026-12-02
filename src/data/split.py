"""Time-ordered data splitting.

Transactions are time dependent, so the model is always trained on the past
and evaluated on the future. Random splitting would let the model "see"
later behaviour and overstate performance.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pandas as pd


def chronological_split(
    df: pd.DataFrame,
    train_end_step: int,
    val_end_step: int,
    time_column: str = "step",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train / validation / test by time.

    Returns:
        (train, validation, test) where
        train: step <= train_end_step,
        validation: train_end_step < step <= val_end_step,
        test: step > val_end_step.
    """
    if train_end_step >= val_end_step:
        raise ValueError("train_end_step must be smaller than val_end_step")

    steps = df[time_column]
    train = df.loc[steps <= train_end_step]
    val = df.loc[(steps > train_end_step) & (steps <= val_end_step)]
    test = df.loc[steps > val_end_step]
    return train, val, test


def split_summary(
    splits: dict[str, pd.DataFrame],
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.DataFrame:
    """Rows, fraud cases, fraud rate and per-hour volumes for each split."""
    rows = []
    for name, part in splits.items():
        n_steps = part[time_column].nunique() if len(part) else 0
        fraud = int(part[target].sum())
        rows.append({
            "dataset": name,
            "first_step": int(part[time_column].min()) if len(part) else None,
            "last_step": int(part[time_column].max()) if len(part) else None,
            "transactions": len(part),
            "fraud_cases": fraud,
            "fraud_rate_pct": 100 * fraud / len(part) if len(part) else float("nan"),
            "transactions_per_step": len(part) / n_steps if n_steps else float("nan"),
            "fraud_per_step": fraud / n_steps if n_steps else float("nan"),
        })
    return pd.DataFrame(rows).set_index("dataset")


def walk_forward_folds(
    df: pd.DataFrame,
    folds: list[dict[str, Any]],
    time_column: str = "step",
) -> Iterator[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]]:
    """Yield expanding-window (train, evaluation) pairs.

    Each fold trains on ``step <= train_end`` and evaluates on
    ``train_end < step <= test_end``.

    Yields:
        (fold_definition, train_df, eval_df)
    """
    steps = df[time_column]
    for fold in folds:
        train_end, test_end = int(fold["train_end"]), int(fold["test_end"])
        if train_end >= test_end:
            raise ValueError(f"Invalid fold {fold}: train_end must be < test_end")
        train = df.loc[steps <= train_end]
        evaluation = df.loc[(steps > train_end) & (steps <= test_end)]
        yield {"train_end": train_end, "test_end": test_end}, train, evaluation
