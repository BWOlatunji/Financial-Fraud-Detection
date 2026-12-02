"""Request and response schemas for the prediction API.

These classes are the formal input/output contract. FastAPI uses them to
validate every request before it reaches the model and to generate the
interactive documentation at ``/docs``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class Transaction(BaseModel):
    """One transaction, described using only information known before approval."""

    # Unknown fields are rejected so that callers cannot accidentally send
    # account identifiers or post-transaction balances.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "transaction_id": "txn-0001",
                "step": 700,
                "type": "TRANSFER",
                "amount": 500000.0,
                "oldbalanceOrg": 500000.0,
                "oldbalanceDest": 0.0,
            }
        },
    )

    transaction_id: str | None = Field(
        default=None, max_length=64,
        description="Optional caller reference, echoed back. Not used by the model.",
    )
    step: int = Field(ge=1, description="Hour index since the start of the log (1 = first hour).")
    type: TransactionType = Field(description="Transaction type.")
    amount: float = Field(ge=0, allow_inf_nan=False, description="Transaction amount.")
    oldbalanceOrg: float = Field(
        ge=0, allow_inf_nan=False, description="Sender balance before the transaction."
    )
    oldbalanceDest: float = Field(
        ge=0, allow_inf_nan=False, description="Recipient balance before the transaction."
    )


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: list[Transaction] = Field(
        min_length=1, description="One or more transactions to score."
    )


class Prediction(BaseModel):
    transaction_id: str | None = None
    fraud_probability: float = Field(description="Model score in [0, 1]; not a calibrated probability.")
    predicted_fraud: int = Field(description="1 = potential fraud, 0 = likely legitimate.")
    prediction: str


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    decision_threshold: float
    prediction_timestamp: str
    predictions: list[Prediction]
    warnings: list[str] = []


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "model_not_loaded"]
    model_version: str | None = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
