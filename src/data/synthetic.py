"""Small PaySim-shaped synthetic dataset.

This exists ONLY so the tests, the CI smoke run and the Docker demo can
exercise the full code path without the 470 MB Kaggle file. It imitates the
structural properties of PaySim that the code depends on (column names,
transaction types, fraud only in TRANSFER / CASH_OUT, falling volume late in
the month). Metrics obtained on it mean nothing about real performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_TYPES = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
_TYPE_PROBS = [0.35, 0.34, 0.22, 0.08, 0.01]


def generate_synthetic_transactions(
    n_legit: int = 30_000,
    fraud_per_step: float = 0.6,
    n_steps: int = 743,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic transaction log with the PaySim column layout."""
    rng = np.random.default_rng(seed)

    # Legitimate volume: daily rhythm (quiet nights) and a collapse after
    # step 400, similar to the real file.
    steps = np.arange(1, n_steps + 1)
    hour = steps % 24
    daily = np.where((hour >= 9) & (hour <= 20), 1.0, 0.08)
    decline = np.where(steps <= 400, 1.0, 0.08)
    weights = daily * decline
    legit_steps = rng.choice(steps, size=n_legit, p=weights / weights.sum())

    legit_type = rng.choice(_TYPES, size=n_legit, p=_TYPE_PROBS)
    legit_amount = np.round(rng.lognormal(mean=11.0, sigma=1.4, size=n_legit), 2)
    has_balance = rng.random(n_legit) > 0.35
    legit_old_org = np.where(
        has_balance, np.round(rng.lognormal(11.5, 1.8, n_legit), 2), 0.0
    )
    inflow = legit_type == "CASH_IN"
    legit_new_org = np.where(
        inflow, legit_old_org + legit_amount, np.maximum(legit_old_org - legit_amount, 0.0)
    )
    legit_old_dest = np.where(
        rng.random(n_legit) > 0.4, np.round(rng.lognormal(12.5, 1.8, n_legit), 2), 0.0
    )
    legit_new_dest = np.where(
        legit_type == "PAYMENT", 0.0, legit_old_dest + legit_amount
    )

    legit = pd.DataFrame({
        "step": legit_steps,
        "type": legit_type,
        "amount": legit_amount,
        "oldbalanceOrg": legit_old_org,
        "newbalanceOrig": np.round(legit_new_org, 2),
        "oldbalanceDest": legit_old_dest,
        "newbalanceDest": np.round(legit_new_dest, 2),
        "isFraud": 0,
    })

    # Fraud: roughly constant count per hour, regardless of legitimate
    # volume; the account is emptied (amount == old balance).
    n_fraud_by_step = rng.poisson(fraud_per_step, size=n_steps)
    fraud_steps = np.repeat(steps, n_fraud_by_step)
    n_fraud = len(fraud_steps)
    fraud_amount = np.minimum(np.round(rng.lognormal(13.0, 1.5, n_fraud), 2), 1e7)
    fraud_dest_empty = rng.random(n_fraud) > 0.35

    fraud = pd.DataFrame({
        "step": fraud_steps,
        "type": rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud),
        "amount": fraud_amount,
        "oldbalanceOrg": fraud_amount,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": np.where(
            fraud_dest_empty, 0.0, np.round(rng.lognormal(12.0, 1.5, n_fraud), 2)
        ),
        "newbalanceDest": 0.0,
        "isFraud": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).sort_values("step", kind="stable")
    df = df.reset_index(drop=True)

    df.insert(3, "nameOrig", "C" + pd.Series(rng.integers(1e8, 1e9, len(df))).astype(str))
    df.insert(6, "nameDest", "C" + pd.Series(rng.integers(1e8, 1e9, len(df))).astype(str))
    df["isFlaggedFraud"] = 0
    df["step"] = df["step"].astype("int32")
    df["isFraud"] = df["isFraud"].astype("int8")
    df["isFlaggedFraud"] = df["isFlaggedFraud"].astype("int8")
    return df
