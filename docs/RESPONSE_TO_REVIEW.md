# Response to the senior data scientist's review

How each point in the review was addressed in the revised submission.
Section numbers (§) refer to `notebooks/fraud_detection.ipynb`.

## Verification status

| Item | Status |
|---|---|
| Unit and integration tests (`pytest`) | 127 pass on Python 3.14 with the pinned libraries, including the API, XGBoost, SHAP, MLflow and Evidently tests. CI runs them on every push |
| Notebook | Executed top to bottom on the full 6,362,620-row dataset (Python 3.14.6, 41 code cells, no errors); outputs saved |
| Reproducibility | Same data, config and library versions gave identical metrics and thresholds across separate training runs. `requirements.lock.txt` records the exact environment of the notebook run |
| Docker | `Dockerfile` on Python 3.14. Its runtime requirements were installed on their own and the API served the production model correctly; build with `docker build` (README §7) |

### Full-data results (test period, steps 632–743)

| | First submission | Raw features, new pipeline | Engineered features (selected) |
|---|---|---|---|
| AUPRC | 0.9689 | 0.9506 | 0.9999 |
| Precision | 0.770 | 0.779 | 1.000 |
| Recall | 0.981 | 0.978 | 0.998 |
| Value recall (share of fraud value caught) | not measured | 0.999 | 0.9998 |
| False alarms | 367 | 347 | 0 |
| Fraud missed | 24 | 28 | 2 |
| Threshold | 0.966 | 0.941 | 0.974 |

The refactor alone changed little (middle column); the engineered features
then removed every false alarm. The two remaining misses are a zero-amount
CASH_OUT that moves no money and one 399,045 transfer.

These numbers are not evidence the approach would work on real transactions.
§8.4 shows the selected model is essentially one PaySim rule: 97.6% of fraud
takes exactly the sender's full balance, and if fraudsters took 90% instead,
the model would catch 6% of them. It is not leakage: every input is known
before the transaction is approved.

## Phase 1 — Notebook

| Review point | Change |
|---|---|
| First 41 cells are code with little explanation | Rebuilt as 13 sections following the recommended outline; every section opens with Markdown explaining what and why. 54 Markdown cells to 41 code cells |
| No introduction or conclusion | §1 Project Overview (business problem, objective, target, metrics, success criteria); §13 Conclusion (findings, recommendations, limitations, deployment, next steps) |
| Experiments mixed with the final workflow | The first 41 cells moved, with their original outputs, to `notebooks/experiments.ipynb`, with a summary table of what was tried and why each was dropped |
| More visualisation | §5: class balance, fraud count and rate by type, log-scale amount distributions, amount against balance, volume/fraud/rate over time, hour-of-day profile. Later sections add PR curves, score distributions, a reliability plot, confusion matrix, cost curves and SHAP charts |
| Investigate the rising fraud prevalence (0.0951% → 0.6173% → 1.3994%) | §5.6. Fraud arrives at a steady ~11 cases per hour in all three periods (11.1, 10.6, 11.2), while transactions per hour fall from 11,696 to 1,722 to 799. It is a denominator effect, most plausibly a simulator artefact. Three alternative explanations are tested in code and ruled out. Walk-forward (§8.3) confirms precision holds at normal volume (99.7–99.9%) |
| Document feature-availability assumptions | §6.1 table and `docs/MODEL_SPEC.md` §2; the `oldbalanceDest` assumption is flagged. A guard test fails if a post-transaction column enters any feature set |
| Walk-forward validation | §8.3 and `scripts/walk_forward.py`: four expanding-window folds, each repeating the full recipe. Recall 99.2–100%, precision 99.7–100% in every window |
| Baseline model | §8.1 and §9.3: a one-line rule, logistic regression and a depth-6 decision tree, scored on validation and (for reporting only) on test. The tree ties XGBoost on validation; on test XGBoost misses 0.4 million against the tree's 7.7 million and raises no false alarm against the tree's one |
| Compare imbalance handling | §8.1, on the raw features where it matters: to reach 98% recall, balanced weighting needs 1,810 alerts, no weighting 2,112, undersampling 7,517. Weighting kept |
| Accuracy should not be the headline | Not reported as a headline anywhere; §1 explains why. Value recall added beside recall: the rule's 96.1% recall hides that it misses 19% of fraud value |
| Explain the business meaning of the threshold | §9.4: detected, missed (listed individually), false alarms, alerts per day, value protected |
| Why is the threshold ~0.97? Calibration | §9.2. In the first submission, class weighting inflated weak-feature scores. The selected model's scores sit near 0 or 1 and their average matches the fraud rate, but mid-range calibration is untested, so scores are documented as rankings |
| Business-cost evaluation | §9.5 and `src/models/evaluate.py`: cost by threshold, cost-optimal threshold chosen on validation by searching every distinct score, sensitivity to the review cost. Cost figures are labelled as assumptions |
| SHAP | §10 and `src/models/explain.py`: global mean \|SHAP\|, dependence plots, and explanations for a typical caught fraud, a typical legitimate transaction and the missed transfer. Causation caveat included |
| Reproducibility | §2: one config file, fixed seed, relative paths, versions printed. No Colab or Windows paths |

## Phase 2 — Python code

| Review point | Change |
|---|---|
| Use a scikit-learn `Pipeline` with `ColumnTransformer` | `src/models/pipeline.py`, `src/features/preprocessing.py`. The saved pipeline takes raw columns and returns probabilities; no manual encoding at inference. Class weighting, early stopping and hyperparameters are preserved; the threshold is persisted beside the pipeline |
| Separate training from inference | `src/models/train.py` against `src/inference/predict.py`; the inference and API modules do not import training code |
| Validate more than missing columns | `src/data/validation.py`: DataFrame type, empty input, missing columns, missing or blank type, unsupported type, non-numeric values, infinities, negative amount, invalid `step`, oversized batch. Negative balances are a configurable business rule. Unusual-but-valid values produce warnings, not errors |
| Load the model once | `load_model_bundle()` is called once; the API loads it at start-up |
| Logging and error handling | `src/logging_config.py` (console and rotating file); `src/exceptions.py` hierarchy. Logs contain counts, versions and error types, never transaction values |
| Function documentation | `predict.py` docstring gives input schema, types, output schema, exceptions, threshold meaning and single/multi-row support |
| Prediction metadata | Output adds `decision_threshold`, `model_version`, `prediction_timestamp` |
| Centralise configuration | `configs/config.yaml`, read by scripts, notebook and API |
| Remove hand-typed metrics | `evaluate_and_register()` computes every stored metric from the model's predictions. `tests/test_model.py::test_metadata_metrics_are_computed_not_typed` recomputes them from the saved model and compares |
| Project structure | Follows the recommended layout: `src/{data,features,models,inference,api,monitoring}`, `tests/`, `configs/`, `scripts/`, `notebooks/`, `models/`, `reports/`, `logs/` |

## Phase 3 — Testing and reproducibility

| Review point | Change |
|---|---|
| Requirements file | `requirements.txt` (pinned), `requirements-api.txt` (runtime only), `requirements-tracking.txt` (MLflow, Evidently) and `requirements.lock.txt` (every package of the results environment) |
| README | Installation, data download, training, notebook, prediction, API, Docker, versioning (file registry and MLflow), monitoring (PSI and Evidently) |
| pytest tests | `tests/`: validation, features, model, predict, monitoring, tracking, API. They need no dataset, and GitHub Actions runs them on every push (`.github/workflows/tests.yml`) |
| Predictions consistent after save and reload | `test_predictions_identical_after_save_and_reload`, `test_predictions_consistent_across_reloads`; also demonstrated in §12.2 (largest difference 0.0) |
| Works outside the notebook | `scripts/train.py`, `predict.py`, `walk_forward.py`, `monitor.py`, `manage_models.py`, `evidently_report.py` |
| Record dataset and model versions | Each model's `metadata.json` holds the dataset SHA-256 and row count, config snapshot, library versions and git commit; the project is under Git |

## Phase 4 — Deployment preparation

| Review point | Change |
|---|---|
| FastAPI endpoint | `src/api/main.py`: `/predict`, `/health`, `/model-info`, `/metrics`, `/monitoring/drift`; Pydantic schemas; structured error responses; optional API key |
| Model versioning | `src/models/registry.py`: immutable timestamped versions, a production pointer, promote/rollback, checksum verification. Every version is mirrored to MLflow (`src/models/tracking.py`) with parameters, metrics and metadata; the MLflow alias `production` follows promotions and rollbacks. `manage_models.py sync-mlflow` copies earlier versions in |
| Docker | `Dockerfile` (Python 3.14 slim, non-root user, health check), `.dockerignore` |
| Basic monitoring | `src/monitoring/`: PSI drift against a training reference profile, performance comparison when labels arrive, service counters, and an Evidently data-drift report including drift in the model's scores (`scripts/evidently_report.py`) |
| Input/output specification | `docs/MODEL_SPEC.md` |
| Security and privacy | README section; identifiers not loaded; API rejects unknown fields; artifacts, data and MLflow files git-ignored; checksum on load; MLflow stores the model with skops, which loads only trusted types |

## Things I found that the review did not ask about

1. **The earliest experiments ran on a truncated file.** The Colab upload had
   764,046 of 6,362,620 rows (steps 1–38). The loader now fails on a
   truncated file.
2. **Early stopping on AUPRC stopped after two trees.** With the engineered
   features validation AUPRC is 1.0 after the first tree and can never
   improve. Every score stayed near 0.5 and the threshold was arbitrary.
   Early stopping now watches log-loss: 714 trees, cleanly separated scores,
   test recall up from 99.60% to 99.84% (§8.2).
3. **My threshold search had a coarse grid**, so the "minimum cost" threshold
   could be worse than the recall-target one. It now searches every distinct
   score, and every chosen threshold sits in the middle of the gap below it.
4. **The model is essentially one simulator rule** (§8.4). This is the most
   important caveat on every number in this project.
5. **Recall by count hides the largest frauds.** PaySim caps a single
   transfer at exactly 10,000,000; the simple rule misses all 40 such
   transfers in the test period, 19% of fraud value. Value recall is now
   reported everywhere.
6. **Hand-made account-emptying transfers scored under 1% in the first
   submission.** Both models now flag them (§12.3); the original sparse input
   matrix is a plausible cause, not a proven one.

## Open questions for my mentor

1. The depth-6 tree is almost as good as XGBoost and can be read as rules.
   Which would you rather see deployed?
2. What review cost, recovery rate and daily review capacity should the cost
   analysis assume?
3. Is there a dataset where fraud does not always take the full balance that
   I could validate on?
