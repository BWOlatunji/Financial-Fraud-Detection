"""Walk-forward (expanding-window) validation.

A single hold-out answers "how did the model do in that one period?".
Walk-forward repeats the whole procedure at several points in time and so
answers the more useful question: "is performance stable, or did we get
lucky with one window?"

Each fold repeats the real training recipe without looking ahead:

    |------- fit -------|-- inner val --|------ evaluate ------|
    1                                train_end              test_end

* the last ``inner_val_fraction`` of the fold's training steps is held back
  for early stopping and threshold selection,
* the evaluation window is scored once, with that threshold.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.data.split import walk_forward_folds
from src.models.evaluate import compute_metrics, select_threshold
from src.models.train import predict_scores, train_model

logger = logging.getLogger(__name__)


def run_walk_forward(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    inner_val_fraction: float = 0.15,
    model_type: str | None = None,
    class_weighting: str | None = None,
    feature_set: str | None = None,
) -> pd.DataFrame:
    """Evaluate the training recipe on each configured fold.

    Returns:
        One row per fold: window boundaries, sizes, prevalence, the chosen
        threshold, AUPRC, ROC-AUC, precision, recall, F1 and alert counts.
    """
    target = config["data"]["target"]
    time_column = config["data"]["time_column"]
    rows = []

    for fold, train_df, eval_df in walk_forward_folds(
        df, config["walk_forward"]["folds"], time_column
    ):
        if len(eval_df) == 0 or eval_df[target].sum() == 0 or train_df[target].sum() == 0:
            logger.warning("Skipping fold %s: no rows or no fraud cases.", fold)
            continue

        inner_cut = int(round(fold["train_end"] * (1 - inner_val_fraction)))
        fit_df = train_df.loc[train_df[time_column] <= inner_cut]
        inner_val_df = train_df.loc[train_df[time_column] > inner_cut]
        if fit_df[target].sum() == 0 or inner_val_df[target].sum() == 0:
            logger.warning("Skipping fold %s: inner split has no fraud cases.", fold)
            continue

        trained = train_model(
            fit_df, inner_val_df, config,
            model_type=model_type, class_weighting=class_weighting, feature_set=feature_set,
        )
        inner_prob = predict_scores(trained.pipeline, inner_val_df, config)
        threshold, _ = select_threshold(
            inner_val_df[target], inner_prob, inner_val_df["amount"], config
        )

        eval_prob = predict_scores(trained.pipeline, eval_df, config)
        metrics = compute_metrics(eval_df[target], eval_prob, threshold, eval_df["amount"])

        rows.append({
            "fit_steps": f"1-{inner_cut}",
            "threshold_steps": f"{inner_cut + 1}-{fold['train_end']}",
            "eval_steps": f"{fold['train_end'] + 1}-{fold['test_end']}",
            "fit_rows": len(fit_df),
            "eval_rows": metrics["n"],
            "eval_fraud": metrics["fraud_cases"],
            "eval_fraud_rate_pct": 100 * metrics["prevalence"],
            "threshold": threshold,
            "auprc": metrics["auprc"],
            "roc_auc": metrics["roc_auc"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "value_recall": metrics["value_recall"],
            "f1": metrics["f1"],
            "alerts": metrics["alerts"],
            "fraud_missed": metrics["false_negatives"],
            "false_alarms": metrics["false_positives"],
        })
        logger.info(
            "Fold eval %s: AUPRC=%.4f precision=%.4f recall=%.4f",
            rows[-1]["eval_steps"], metrics["auprc"], metrics["precision"], metrics["recall"],
        )

    return pd.DataFrame(rows)
