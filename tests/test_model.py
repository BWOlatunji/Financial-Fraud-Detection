"""Training, evaluation, thresholding, versioning and reproducibility."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.split import chronological_split
from src.exceptions import ModelIntegrityError, ModelNotFoundError
from src.models.evaluate import (
    business_cost,
    compute_metrics,
    prior_corrected_probability,
    select_threshold_min_cost,
    select_threshold_min_recall,
    threshold_table,
)
from src.models.pipeline import build_pipeline, positive_class_weight
from src.models.registry import (
    list_versions,
    load_model_version,
    production_version,
    promote_version,
)
from src.models.train import predict_scores, run_training, train_model
from src.models.validation import run_walk_forward

COSTS = {
    "review_cost_per_alert": 50.0,
    "false_positive_friction_cost": 100.0,
    "fraud_loss_fraction": 1.0,
    "fraud_recovery_fraction": 1.0,
}


# ---------------------------------------------------------- evaluation ----
def test_compute_metrics_known_case():
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.1, 0.2, 0.9, 0.8, 0.95, 0.3]
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert (m["true_positives"], m["false_positives"]) == (2, 1)
    assert (m["false_negatives"], m["true_negatives"]) == (1, 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["alerts"] == 3
    json.dumps(m)  # must be serialisable for metadata.json
    assert "value_recall" not in m  # only with amounts


def test_value_recall_weights_by_amount():
    y_true = [1, 1, 0]
    y_prob = [0.9, 0.1, 0.2]
    m = compute_metrics(y_true, y_prob, 0.5, amounts=[100.0, 900.0, 50.0])
    assert m["recall"] == pytest.approx(0.5)
    assert m["value_recall"] == pytest.approx(0.1)
    assert m["fraud_value_missed"] == pytest.approx(900.0)


def test_min_recall_threshold_meets_target():
    rng = np.random.default_rng(0)
    y_true = (rng.random(5000) < 0.05).astype(int)
    y_prob = np.clip(rng.normal(0.3 + 0.4 * y_true, 0.15), 0, 1)
    threshold = select_threshold_min_recall(y_true, y_prob, min_recall=0.9)
    assert compute_metrics(y_true, y_prob, threshold)["recall"] >= 0.9
    # A higher threshold would break the recall target.
    higher = np.min(y_prob[y_prob > threshold])
    assert compute_metrics(y_true, y_prob, higher)["recall"] < 0.9 or \
        compute_metrics(y_true, y_prob, higher)["precision"] <= \
        compute_metrics(y_true, y_prob, threshold)["precision"]


def test_business_cost_arithmetic():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    amounts = np.array([1000.0, 5000.0, 200.0, 300.0])
    cost = business_cost(y_true, y_pred, amounts, COSTS)
    assert cost["fraud_value_detected"] == 1000.0
    assert cost["missed_fraud_loss"] == 5000.0
    assert cost["alerts_for_manual_review"] == 2
    assert cost["review_cost"] == 100.0
    assert cost["false_positive_friction_cost"] == 100.0
    assert cost["total_cost"] == 5200.0


def test_min_cost_threshold_is_the_cheapest_in_the_table():
    rng = np.random.default_rng(1)
    y_true = (rng.random(3000) < 0.05).astype(int)
    y_prob = np.clip(rng.normal(0.3 + 0.4 * y_true, 0.15), 0, 1)
    amounts = rng.lognormal(8, 1, 3000)
    table = threshold_table(y_true, y_prob, amounts, COSTS)
    chosen = select_threshold_min_cost(y_true, y_prob, amounts, COSTS)
    chosen_cost = business_cost(y_true, y_prob >= chosen, amounts, COSTS)["total_cost"]
    # Searching every distinct score can only match or beat the reporting grid...
    assert chosen_cost <= table["total_cost"].min() + 1e-6
    # ...and equals a brute-force search.
    brute = min(business_cost(y_true, y_prob >= t, amounts, COSTS)["total_cost"]
                for t in np.unique(y_prob))
    assert chosen_cost == pytest.approx(brute)


def test_threshold_table_matches_business_cost():
    rng = np.random.default_rng(2)
    y_true = (rng.random(2000) < 0.05).astype(int)
    y_prob = rng.random(2000)
    amounts = rng.lognormal(8, 1, 2000)
    table = threshold_table(y_true, y_prob, amounts, COSTS, thresholds=[0.1, 0.5, 0.9])
    for _, row in table.iterrows():
        expected = business_cost(y_true, y_prob >= row["threshold"], amounts, COSTS)
        for key, value in expected.items():
            assert row[key] == pytest.approx(value)


def test_threshold_sits_in_the_middle_of_a_score_gap():
    # Two clusters of scores, as the 2-tree model produced: any threshold in
    # the gap makes the same decisions, so choose its middle.
    y_true = np.array([0] * 50 + [1] * 5)
    y_prob = np.array([0.45] * 50 + [0.55] * 5)
    amounts = np.full(55, 1000.0)
    assert select_threshold_min_recall(y_true, y_prob, 0.98) == pytest.approx(0.50)
    assert select_threshold_min_cost(y_true, y_prob, amounts, COSTS) == pytest.approx(0.50)


def test_class_weight_schemes():
    assert positive_class_weight(1000, 10, "none") == 1.0
    assert positive_class_weight(1000, 10, "sqrt") == pytest.approx(10.0)
    assert positive_class_weight(1000, 10, "balanced") == pytest.approx(100.0)
    with pytest.raises(ValueError):
        positive_class_weight(1000, 0, "balanced")


def test_prior_correction_reduces_inflated_scores():
    corrected = prior_corrected_probability(np.array([0.5, 0.99]), pos_weight=1000)
    assert corrected[0] == pytest.approx(1 / 1001)
    assert (corrected < np.array([0.5, 0.99])).all()


# ------------------------------------------------------------ training ----
@pytest.mark.parametrize("model_type", ["decision_tree", "logistic_regression"])
def test_baselines_train_and_beat_chance(config, sample_df, model_type):
    train, val, _ = chronological_split(sample_df, 520, 631)
    trained = train_model(train, val, config, model_type=model_type)
    prob = predict_scores(trained.pipeline, val, config)
    assert prob.shape == (len(val),)
    assert ((prob >= 0) & (prob <= 1)).all()
    metrics = compute_metrics(val["isFraud"], prob, 0.5)
    assert metrics["auprc"] > 3 * metrics["prevalence"]


def test_pipeline_accepts_raw_dataframe(config, sample_df, valid_transactions):
    train, val, _ = chronological_split(sample_df, 520, 631)
    trained = train_model(train, val, config)
    # No manual encoding needed: raw columns in, probabilities out.
    prob = trained.pipeline.predict_proba(valid_transactions)[:, 1]
    assert prob.shape == (5,)


def test_training_is_reproducible(config, sample_df):
    train, val, _ = chronological_split(sample_df, 520, 631)
    first = predict_scores(train_model(train, val, config).pipeline, val, config)
    second = predict_scores(train_model(train, val, config).pipeline, val, config)
    np.testing.assert_array_equal(first, second)


def test_engineered_feature_set_trains(config, sample_df):
    train, val, _ = chronological_split(sample_df, 520, 631)
    trained = train_model(train, val, config, feature_set="engineered")
    assert "hour_of_day" in trained.model_features
    assert "step" not in trained.model_features


def test_xgboost_pipeline_with_early_stopping(base_config, sample_df):
    pytest.importorskip("xgboost")
    cfg = copy.deepcopy(base_config)
    cfg["model"]["params"]["n_estimators"] = 60
    cfg["model"]["early_stopping_rounds"] = 10
    train, val, _ = chronological_split(sample_df, 520, 631)
    trained = train_model(train, val, cfg)
    assert trained.model_type == "xgboost"
    assert trained.best_iteration is not None
    prob = predict_scores(trained.pipeline, val, cfg)
    assert compute_metrics(val["isFraud"], prob, 0.5)["auprc"] > 0.5


def test_shap_contributions_sum_to_model_output(base_config, sample_df):
    xgb = pytest.importorskip("xgboost")
    if "stub" in xgb.__version__:
        pytest.skip("requires the real xgboost package")
    from scipy.special import expit

    from src.models.explain import shap_contributions

    cfg = copy.deepcopy(base_config)
    cfg["model"]["params"]["n_estimators"] = 30
    train, val, _ = chronological_split(sample_df, 520, 631)
    trained = train_model(train, None, cfg)
    X = val[cfg["features"]["required_inputs"]].head(50)
    contributions = shap_contributions(trained.pipeline, X)
    np.testing.assert_allclose(
        expit(contributions.sum(axis=1)),
        trained.pipeline.predict_proba(X)[:, 1],
        rtol=1e-3, atol=1e-4,
    )


def test_walk_forward_returns_one_row_per_fold(config, sample_df):
    results = run_walk_forward(sample_df[sample_df["step"] <= 631], config)
    assert len(results) == len(config["walk_forward"]["folds"])
    assert results["auprc"].between(0, 1).all()
    assert {"eval_steps", "precision", "recall", "value_recall", "threshold"} <= set(results.columns)


# ------------------------------------------- registry and metadata -------
def test_run_training_registers_a_version(config, training_result):
    version = training_result["version"]
    model_dir = Path(training_result["model_dir"])
    assert (model_dir / "model.joblib").is_file()
    assert (model_dir / "metadata.json").is_file()
    assert production_version(config["paths"]["models_dir"]) == version
    assert version in list_versions(config["paths"]["models_dir"])["versions"]


def test_metadata_metrics_are_computed_not_typed(config, sample_df, training_result):
    """Recompute test metrics from the saved model; they must equal the metadata."""
    pipeline, threshold, metadata = load_model_version(config["paths"]["models_dir"])
    _, _, test = chronological_split(sample_df, 520, 631)
    recomputed = compute_metrics(
        test["isFraud"], predict_scores(pipeline, test, config), threshold, test["amount"]
    )
    for key in ("auprc", "roc_auc", "precision", "recall", "f1", "value_recall",
                "true_positives", "false_positives", "false_negatives", "true_negatives"):
        assert metadata["metrics"]["test"][key] == pytest.approx(recomputed[key])


def test_metadata_records_provenance(training_result):
    metadata = training_result["metadata"]
    for key in ("model_version", "created_at", "artifact_sha256", "library_versions",
                "threshold", "threshold_selection", "dataset", "random_seed",
                "config_snapshot", "reference_profile", "allowed_types", "model_features"):
        assert key in metadata
    assert metadata["threshold_selection"]["selected_on"] == "validation"


def test_predictions_identical_after_save_and_reload(config, sample_df, training_result):
    """The reviewer's consistency check: in-memory model == reloaded model."""
    train, val, test = chronological_split(sample_df, 520, 631)
    in_memory = train_model(train, val, config).pipeline
    reloaded, _, _ = load_model_version(config["paths"]["models_dir"])
    np.testing.assert_allclose(
        predict_scores(in_memory, test, config),
        predict_scores(reloaded, test, config),
        rtol=0, atol=1e-12,
    )


def test_promote_and_rollback(config, sample_df, training_result):
    models_dir = config["paths"]["models_dir"]
    first = training_result["version"]
    second = run_training(config, df=sample_df, promote=True)["version"]
    assert second != first
    assert production_version(models_dir) == second

    promote_version(models_dir, first)  # roll back
    assert production_version(models_dir) == first
    _, _, metadata = load_model_version(models_dir)
    assert metadata["model_version"] == first

    with pytest.raises(ModelNotFoundError):
        promote_version(models_dir, "v-does-not-exist")


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model_version(tmp_path)
    with pytest.raises(FileNotFoundError):  # backwards compatible
        load_model_version(tmp_path)


def test_tampered_artifact_is_refused(config, sample_df, tmp_path):
    cfg = copy.deepcopy(config)
    cfg["paths"]["models_dir"] = str(tmp_path / "models")
    result = run_training(cfg, df=sample_df)
    artifact = Path(result["model_dir"]) / "model.joblib"
    with artifact.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ModelIntegrityError):
        load_model_version(cfg["paths"]["models_dir"])


def test_build_pipeline_rejects_unknown_model(config):
    from src.exceptions import ConfigError
    with pytest.raises(ConfigError):
        build_pipeline(config, model_type="random_guess")
