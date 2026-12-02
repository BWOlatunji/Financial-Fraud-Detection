"""Features derived from the five pre-transaction inputs.

Feature availability rule
-------------------------
A feature may be used only if it is known at the moment the bank must decide
whether to approve the transaction. That rules out ``newbalanceOrig``,
``newbalanceDest`` and anything computed from them (the "balance error"
features explored in the first submission), because those values exist only
after the transaction has been processed.

Everything below is computed from ``step``, ``amount``, ``oldbalanceOrg`` and
``oldbalanceDest`` alone, so it passes that rule by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ENGINEERED_COLUMNS = [
    "hour_of_day",
    "amount_to_orig_balance",
    "drains_orig_account",
    "amount_exceeds_orig_balance",
    "dest_balance_is_zero",
]

_RATIO_CAP = 10.0


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``X`` with the engineered columns appended.

    * ``hour_of_day`` - ``step % 24``. ``step`` is an hour counter that only
      ever grows, so every future transaction has a value the model never
      saw in training. Hour of day repeats, so it generalises.
    * ``amount_to_orig_balance`` - share of the sender's balance being moved,
      capped at 10 (also 10 when the balance is zero but the amount is not).
    * ``drains_orig_account`` - 1 when the amount equals the full balance.
    * ``amount_exceeds_orig_balance`` - 1 when the amount is larger than the
      balance on record.
    * ``dest_balance_is_zero`` - 1 when the recipient balance on record is 0.

    This function must stay importable at this path: the saved pipeline
    refers to it by name.
    """
    X = X.copy()
    amount = X["amount"].astype("float64")
    balance = X["oldbalanceOrg"].astype("float64")

    X["hour_of_day"] = (X["step"].astype("int64") % 24).astype("float64")

    ratio = np.full(len(X), _RATIO_CAP, dtype="float64")
    has_balance = (balance > 0).to_numpy()
    ratio[has_balance] = np.minimum(
        amount.to_numpy()[has_balance] / balance.to_numpy()[has_balance], _RATIO_CAP
    )
    ratio[(~has_balance) & (amount.to_numpy() == 0)] = 0.0
    X["amount_to_orig_balance"] = ratio

    X["drains_orig_account"] = (
        has_balance & np.isclose(amount.to_numpy(), balance.to_numpy())
    ).astype("float64")
    X["amount_exceeds_orig_balance"] = (amount > balance).astype("float64")
    X["dest_balance_is_zero"] = (X["oldbalanceDest"] == 0).astype("float64")
    return X
