"""Model evaluation: metrics, threshold selection and business cost.

Every number that ends up in a model's metadata is produced by the
functions in this module from actual predictions. Nothing is typed in by
hand, so the metadata cannot describe a different model than the one saved.

Accuracy is deliberately not reported as a headline metric: with ~0.1%
fraud, predicting "legitimate" for everything is 99.9% accurate and useless.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def compute_metrics(y_true, y_prob, threshold: float, amounts=None) -> dict[str, Any]:
    """Threshold-free and threshold-dependent metrics for one dataset.

    Returns a JSON-serialisable dict with: n, fraud_cases, prevalence, auprc,
    roc_auc, brier_score, threshold, precision, recall, f1,
    false_positive_rate, alerts, and the four confusion-matrix cells.

    If ``amounts`` (transaction values) is given, also: fraud_value,
    fraud_value_detected, fraud_value_missed and value_recall. Recall by count
    and recall by value can tell different stories: in PaySim the largest
    frauds (exactly 10,000,000, the simulator's per-transfer cap) are the ones
    a simple account-emptying rule misses.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    both_classes = len(np.unique(y_true)) == 2

    metrics = {
        "n": int(len(y_true)),
        "fraud_cases": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "auprc": float(average_precision_score(y_true, y_prob)) if both_classes else None,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else None,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "false_positive_rate": _safe_div(fp, fp + tn),
        "alerts": int(tp + fp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    if amounts is not None:
        amounts = np.asarray(amounts, dtype=float)
        fraud_value = float(amounts[y_true == 1].sum())
        detected = float(amounts[(y_true == 1) & (y_pred == 1)].sum())
        metrics.update({
            "fraud_value": fraud_value,
            "fraud_value_detected": detected,
            "fraud_value_missed": fraud_value - detected,
            "value_recall": _safe_div(detected, fraud_value),
        })
    return metrics


def _midpoint_below(threshold: float, y_prob) -> float:
    """Move a threshold to the middle of the empty gap just below it.

    Thresholds found by searching the data sit exactly on a transaction's
    score, so a tiny change in that score flips the decision. The midpoint
    between the threshold and the next lower score makes the same decisions
    on this data with the largest possible margin on both sides.
    """
    below = np.asarray(y_prob, dtype=float)
    below = below[below < threshold]
    if len(below) == 0:
        return float(threshold)
    return float((threshold + below.max()) / 2)


def select_threshold_min_recall(y_true, y_prob, min_recall: float) -> float:
    """Highest-precision threshold whose recall is at least ``min_recall``.

    If no threshold reaches the target recall, the threshold with the highest
    recall is returned. The result is placed in the middle of the gap below
    the chosen score (see ``_midpoint_below``).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    precisions, recalls = precisions[:-1], recalls[:-1]

    eligible = np.flatnonzero(recalls >= min_recall)
    if len(eligible) == 0:
        chosen = float(thresholds[np.argmax(recalls)])
    else:
        best = eligible[np.argmax(precisions[eligible])]
        chosen = float(thresholds[best])
    return _midpoint_below(chosen, y_prob)


def business_cost(y_true, y_pred, amounts, costs: dict[str, float]) -> dict[str, float]:
    """Translate a set of decisions into money, under the configured assumptions.

    * Missed fraud (FN): lose ``fraud_loss_fraction`` x transaction amount.
    * Every alert (TP + FP): pay ``review_cost_per_alert`` for an analyst.
    * False alarm (FP): additionally pay ``false_positive_friction_cost``
      for inconveniencing a genuine customer.
    * Caught fraud (TP): ``fraud_recovery_fraction`` x amount is prevented.

    ``total_cost`` = missed-fraud loss + review cost + friction cost
                     + unrecovered part of caught fraud.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    amounts = np.asarray(amounts, dtype=float)

    tp = (y_true == 1) & (y_pred == 1)
    fp = (y_true == 0) & (y_pred == 1)
    fn = (y_true == 1) & (y_pred == 0)

    missed_fraud_loss = float(amounts[fn].sum()) * costs["fraud_loss_fraction"]
    fraud_value_detected = float(amounts[tp].sum()) * costs["fraud_recovery_fraction"]
    unrecovered = float(amounts[tp].sum()) * (1 - costs["fraud_recovery_fraction"])
    alerts = int(tp.sum() + fp.sum())
    review_cost = alerts * costs["review_cost_per_alert"]
    friction_cost = int(fp.sum()) * costs["false_positive_friction_cost"]

    return {
        "alerts_for_manual_review": alerts,
        "fraud_detected": int(tp.sum()),
        "fraud_missed": int(fn.sum()),
        "false_alarms": int(fp.sum()),
        "fraud_value_detected": fraud_value_detected,
        "missed_fraud_loss": missed_fraud_loss,
        "review_cost": float(review_cost),
        "false_positive_friction_cost": float(friction_cost),
        "total_cost": missed_fraud_loss + unrecovered + review_cost + friction_cost,
    }


def default_threshold_grid(y_prob, n_quantiles: int = 60) -> np.ndarray:
    """Fixed round thresholds plus quantiles of the highest scores."""
    y_prob = np.asarray(y_prob, dtype=float)
    fixed = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                      0.95, 0.97, 0.99, 0.995, 0.999])
    top = y_prob[y_prob >= np.quantile(y_prob, 0.90)] if len(y_prob) else y_prob
    quantiles = np.quantile(top, np.linspace(0, 1, n_quantiles)) if len(top) else []
    grid = np.unique(np.clip(np.concatenate([fixed, quantiles]), 1e-6, 1.0))
    return grid


def _cost_curve(y_true, y_prob, amounts, costs: dict[str, float], thresholds) -> pd.DataFrame:
    """Vectorised ``business_cost`` + precision/recall at many thresholds.

    Sorts once and uses cumulative sums, so evaluating every distinct score
    of a 200,000-row period takes well under a second.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    order = np.argsort(-y_prob, kind="mergesort")
    scores = y_prob[order]
    fraud = y_true[order]
    value = amounts[order] * fraud
    tp_cum = np.concatenate([[0], np.cumsum(fraud)])
    fp_cum = np.concatenate([[0], np.cumsum(1 - fraud)])
    tpv_cum = np.concatenate([[0.0], np.cumsum(value)])

    # Number of rows with score >= threshold (scores are sorted descending).
    flagged = np.searchsorted(-scores, -thresholds, side="right")
    tp, fp, tp_value = tp_cum[flagged], fp_cum[flagged], tpv_cum[flagged]
    total_fraud, total_value = int(fraud.sum()), float(value.sum())

    missed_loss = (total_value - tp_value) * costs["fraud_loss_fraction"]
    unrecovered = tp_value * (1 - costs["fraud_recovery_fraction"])
    review = flagged * costs["review_cost_per_alert"]
    friction = fp * costs["false_positive_friction_cost"]

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(flagged > 0, tp / np.maximum(flagged, 1), 0.0)
    return pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": tp / total_fraud if total_fraud else np.zeros(len(thresholds)),
        "value_recall": tp_value / total_value if total_value else np.zeros(len(thresholds)),
        "alerts_for_manual_review": flagged.astype(int),
        "fraud_detected": tp.astype(int),
        "fraud_missed": (total_fraud - tp).astype(int),
        "false_alarms": fp.astype(int),
        "fraud_value_detected": tp_value * costs["fraud_recovery_fraction"],
        "missed_fraud_loss": missed_loss,
        "review_cost": review.astype(float),
        "false_positive_friction_cost": friction.astype(float),
        "total_cost": missed_loss + unrecovered + review + friction,
    })


def threshold_table(
    y_true, y_prob, amounts, costs: dict[str, float], thresholds=None
) -> pd.DataFrame:
    """Precision, recall, workload and cost at a readable range of thresholds.

    For reporting. Threshold *selection* searches every distinct score
    instead (``select_threshold_min_cost``), because a fixed grid can miss
    the best point entirely when scores are clustered.
    """
    if thresholds is None:
        thresholds = default_threshold_grid(y_prob)
    return _cost_curve(y_true, y_prob, amounts, costs, thresholds)


def select_threshold_min_cost(y_true, y_prob, amounts, costs: dict[str, float]) -> float:
    """Threshold with the lowest total business cost on the given data.

    Every distinct score is a candidate, plus "flag nothing". Among equally
    cheap options the one with the fewest alerts wins; the result is then
    placed in the middle of the gap below it.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    distinct = np.unique(y_prob)[::-1]  # highest first, so ties keep fewer alerts
    flag_nothing = np.nextafter(distinct[0], np.inf) if len(distinct) else 1.0
    candidates = np.concatenate([[flag_nothing], distinct])
    curve = _cost_curve(y_true, y_prob, amounts, costs, candidates)
    chosen = float(candidates[int(np.argmin(curve["total_cost"].to_numpy()))])
    if chosen == flag_nothing:
        return chosen
    return _midpoint_below(chosen, y_prob)


def select_threshold(
    y_true, y_prob, amounts, config: dict[str, Any]
) -> tuple[float, dict[str, Any]]:
    """Apply the strategy named in the config.

    Returns:
        (threshold, description) - the description is stored in the model
        metadata so anyone can see how the threshold was chosen.
    """
    strategy = config["threshold"]["strategy"]
    if strategy == "min_recall":
        min_recall = float(config["threshold"]["min_recall"])
        threshold = select_threshold_min_recall(y_true, y_prob, min_recall)
        return threshold, {"strategy": strategy, "min_recall": min_recall,
                           "selected_on": "validation"}
    if strategy == "min_cost":
        threshold = select_threshold_min_cost(
            y_true, y_prob, amounts, config["business_costs"]
        )
        return threshold, {"strategy": strategy,
                           "business_costs": dict(config["business_costs"]),
                           "selected_on": "validation"}
    raise ValueError(f"Unknown threshold strategy: {strategy!r}")


def prior_corrected_probability(y_prob, pos_weight: float) -> np.ndarray:
    """Undo the probability inflation caused by up-weighting fraud rows.

    Training with ``scale_pos_weight = w`` makes the model behave as if fraud
    were ``w`` times more common than it is, which multiplies the predicted
    odds by roughly ``w``. Dividing the odds by ``w`` gives an estimate
    closer to the true fraud probability at training-period prevalence:

        p_corrected = p / (p + w * (1 - p))
    """
    y_prob = np.asarray(y_prob, dtype=float)
    return y_prob / (y_prob + pos_weight * (1.0 - y_prob))
