"""Load the raw PaySim dataset and check that it is what we expect."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from src.exceptions import DataError

logger = logging.getLogger(__name__)

RAW_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]

# Account identifiers are never needed for modelling, so they are not loaded
# unless explicitly requested. This also keeps them out of memory and logs.
MODELLING_COLUMNS = [c for c in RAW_COLUMNS if c not in ("nameOrig", "nameDest")]

_DTYPES = {
    "step": "int32",
    "type": "str",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, used to record exactly which dataset trained a model."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_data(
    path: str | Path,
    include_account_ids: bool = False,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read the PaySim CSV.

    Args:
        path: Location of the CSV file.
        include_account_ids: Also load ``nameOrig`` / ``nameDest``.
        nrows: Read only the first ``nrows`` rows (quick experiments).

    Returns:
        DataFrame with the modelling columns, validated by
        :func:`validate_training_data`.

    Raises:
        DataError: file missing, columns missing, or contents fail validation.
    """
    path = Path(path)
    if not path.is_file():
        raise DataError(
            f"Dataset not found: {path}. Download it from "
            "https://www.kaggle.com/datasets/ealaxi/paysim1 and place the CSV "
            "there (see README), or pass a different path."
        )

    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in MODELLING_COLUMNS if c not in header]
    if missing:
        raise DataError(f"Dataset is missing expected columns: {missing}")

    usecols = RAW_COLUMNS if include_account_ids else MODELLING_COLUMNS
    try:
        df = pd.read_csv(path, usecols=usecols, dtype=_DTYPES, nrows=nrows)
    except (ValueError, TypeError) as exc:
        # Typically a truncated file: the last row is incomplete and cannot
        # be cast. (This happened in the first version of this project.)
        raise DataError(
            f"Could not parse {path.name}: {exc}. The file may be truncated or "
            "corrupted; re-download it and compare the file size."
        ) from exc

    validate_training_data(df)
    logger.info(
        "Loaded dataset %s: %d rows, %d fraud (%.4f%%)",
        path.name, len(df), int(df["isFraud"].sum()), 100 * df["isFraud"].mean(),
    )
    return df


def validate_training_data(df: pd.DataFrame) -> None:
    """Fail fast if the historical data cannot be trusted for training.

    Raises:
        DataError: on empty data, nulls, non-binary target, or negative values.
    """
    if df.empty:
        raise DataError("Dataset is empty.")

    null_counts = df.isnull().sum()
    if null_counts.any():
        raise DataError(
            f"Dataset contains missing values: {null_counts[null_counts > 0].to_dict()}"
        )

    if not df["isFraud"].isin([0, 1]).all():
        raise DataError("Target column isFraud must contain only 0 and 1.")

    if (df["step"] < 1).any():
        raise DataError("Column step must be >= 1.")

    for column in ("amount", "oldbalanceOrg", "oldbalanceDest"):
        if (df[column] < 0).any():
            raise DataError(f"Column {column} contains negative values.")
