# Model input and output specification

This is the contract between the fraud model and anything that calls it
(`predict_fraud`, `scripts/predict.py`, or the API). The same rules are
enforced in code by `src/data/validation.py` and `src/api/schemas.py`.

## 1. What the model does

Given a transaction that has been **requested but not yet approved**, it
returns a fraud score and a decision (`Potential Fraud` / `Likely Legitimate`).

- Model: XGBoost classifier inside a scikit-learn `Pipeline`
  (feature step → `ColumnTransformer` → classifier).
- Training data: PaySim synthetic mobile-money log
  (<https://www.kaggle.com/datasets/ealaxi/paysim1>), 6,362,620 transactions,
  8,213 fraud (0.129%).
- Each trained model is a version in `models/`; its `metadata.json` records
  metrics, threshold, config, dataset hash and library versions.

## 2. Inputs

One record per transaction. A request may contain one or many.

| Field | Type | Required | Rule | Meaning |
|---|---|---|---|---|
| `step` | integer | yes | ≥ 1 | Hour index since the start of the log (1 = first hour) |
| `type` | string | yes | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` | Transaction type |
| `amount` | number | yes | ≥ 0, finite | Amount requested |
| `oldbalanceOrg` | number | yes | ≥ 0, finite | Sender's balance **before** the transaction |
| `oldbalanceDest` | number | yes | ≥ 0, finite | Recipient's balance **before** the transaction |
| `transaction_id` | string | no (API only) | ≤ 64 chars | Caller's reference; echoed back, never used by the model |

### Feature availability assumptions

A feature is allowed only if it exists at the moment of the approve/decline
decision, regardless of how much it would improve the metrics.

| Field | Available before approval? | Used? | Assumption / note |
|---|---|---|---|
| `step` | Yes | Yes | The bank knows the current time. See limitation in §5. |
| `type` | Yes | Yes | Part of the request. |
| `amount` | Yes | Yes | Part of the request. |
| `oldbalanceOrg` | Yes | Yes | Sender's ledger balance is read before debiting. |
| `oldbalanceDest` | Yes, **if** the recipient is held at the same institution | Yes | For external or merchant recipients the bank may not see this. PaySim records 0 for merchants. Confirm with the core-banking team before relying on it. |
| `newbalanceOrig`, `newbalanceDest` | **No** – written after processing | No | Post-transaction. Using them (or the "balance error" features built on them) is target leakage. |
| `isFlaggedFraud` | No – output of an existing rule on the completed transfer | No | Also only 16 positives. |
| `nameOrig`, `nameDest` | Yes | No | Identifiers; not loaded, not logged. |

The engineered feature set (`hour_of_day`, `amount_to_orig_balance`,
`drains_orig_account`, `amount_exceeds_orig_balance`, `dest_balance_is_zero`)
is computed only from the five fields above, so it inherits their availability.

### Invalid vs unusual

| Situation | Behaviour |
|---|---|
| Not a DataFrame / empty / missing column | Rejected (`InvalidInputTypeError`, `EmptyInputError`, `MissingColumnsError`) |
| Null or blank value | Rejected (`MissingValuesError`) |
| Unknown transaction type | Rejected (`UnsupportedTransactionTypeError`) |
| Text in a numeric field, ±infinity, negative amount, `step` < 1 or fractional | Rejected (`InvalidValueError`) |
| Negative balance | Rejected by default. This is a **business rule**: set `validation.allow_negative_balances: true` if overdrafts are valid |
| Zero amount | Accepted, with a warning |
| Amount or balance above anything seen in training | Accepted, with a warning (the score is an extrapolation) |

All errors derive from `InputValidationError` (itself a `ValueError`). The API
returns HTTP 422 for them. Messages contain column names and row positions,
never values.

## 3. Outputs

| Field | Type | Meaning |
|---|---|---|
| `fraud_probability` | float 0–1 | Model score. **A ranking score, not a calibrated probability** (see §4) |
| `predicted_fraud` | 0 / 1 | 1 if `fraud_probability >= decision_threshold` |
| `prediction` | string | `Potential Fraud` or `Likely Legitimate` |
| `decision_threshold` | float | Threshold applied; saved with the model version |
| `model_version` | string | e.g. `v20261113-141500`; identifies the exact artifact |
| `prediction_timestamp` | string | UTC, ISO-8601 |

`model_version` + `prediction_timestamp` + `decision_threshold` make each
decision traceable: the version folder holds the model, its metrics and the
configuration that produced it.

### API example

```
POST /predict
{
  "transactions": [
    {"transaction_id": "txn-0001", "step": 700, "type": "TRANSFER",
     "amount": 500000, "oldbalanceOrg": 500000, "oldbalanceDest": 0}
  ]
}
```

```
200 OK
{
  "model_version": "v20261113-141500",
  "decision_threshold": 0.9740,
  "prediction_timestamp": "2026-11-13T14:20:05+00:00",
  "predictions": [
    {"transaction_id": "txn-0001", "fraud_probability": 0.9999996,
     "predicted_fraud": 1, "prediction": "Potential Fraud"}
  ],
  "warnings": []
}
```

(Values shown are illustrative.)

| Status | When |
|---|---|
| 200 | Scored |
| 401 | `FRAUD_API_KEY` is set and the `X-API-Key` header is missing or wrong |
| 413 | More than `api.max_transactions_per_request` transactions |
| 422 | Request fails schema or validation rules |
| 503 | No model loaded |
| 500 | Unexpected error (details in the server log only) |

## 4. The decision threshold

- Chosen on the **validation** period, never on test: the highest-precision
  threshold that still catches at least 98% of validation fraud
  (`threshold.strategy: min_recall`). An alternative, `min_cost`, picks the
  threshold with the lowest total business cost.
- The search returns a transaction's score; the threshold is then moved to
  the middle of the empty gap just below it, so a tiny change in one score
  cannot flip a decision. For the production model (`v20261125-084443`) the
  gap on validation runs from 0.9683 to 0.9796 and the threshold is 0.9740.
- With the engineered features and log-loss early stopping, scores sit near
  0 or 1: 1,178 of 1,180 validation frauds score at least 0.999 and 189,792
  of 191,147 transactions score below 0.001. The average score matches the
  fraud rate, but only 29 transactions fall in between, so calibration in the
  middle range is untested.
- Consequently, do not present `fraud_probability` to anyone as "the chance
  this is fraud". Use it to rank and to compare against the threshold.
- With the raw feature set scores are inflated by class weighting
  (`scale_pos_weight ≈ 1051`), which is why that model's threshold is high
  (≈0.94–0.97).

## 5. Known limitations

1. **Synthetic data.** PaySim is a simulation. Fraud in it follows a simple
   script (empty the account by TRANSFER, then CASH_OUT). Real fraud is more
   varied and adapts.
2. **The selected model is essentially one simulator rule.** On the test
   period it reaches recall 0.9984, value recall 0.9998 and precision 1.000
   because 97.6% of PaySim fraud takes exactly the sender's full balance. If
   fraudsters took 90% of the balance instead, it would catch 6% of them; if
   legitimate customers emptied their accounts, it would flag all of them
   (notebook §8.4). A real deployment would not see separation like this.
3. **Zero-amount labels.** 16 transactions labelled fraud move no money; they
   are kept, and value recall shows a missed one costs nothing.
4. **Prevalence shift.** Fraud rate differs 15× between the training and test
   periods. Precision depends on prevalence, so precision measured on one
   period does not transfer to another.
5. **No customer history.** Each transaction is scored in isolation; there
   are no velocity or behavioural features.
6. **Cost figures are assumptions.** The business-cost analysis uses
   placeholder costs from `configs/config.yaml`.
