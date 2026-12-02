# Financial Fraud Detection

Scores a transaction for fraud risk **before it is approved**, using the
PaySim mobile-money dataset. The project contains the analysis notebook, a
reusable training pipeline, a prediction API, tests and basic monitoring.

This is the revised submission following the senior data scientist's review.
`docs/RESPONSE_TO_REVIEW.md` maps every review point to what changed.

> **Status.** A learning project on synthetic data. It is deployable locally;
> it is not validated for real transactions. See "Limitations".

## Contents

```
financial-fraud-detection/
├── .github/workflows/tests.yml  CI: runs pytest on every push
├── configs/config.yaml        All settings: paths, split, features, model, threshold, costs, tracking
├── data/raw/                  Put the Kaggle CSV here (not committed)
├── docs/
│   ├── MODEL_SPEC.md          Input/output specification and feature-availability assumptions
│   └── RESPONSE_TO_REVIEW.md  Review point -> change
├── notebooks/
│   ├── fraud_detection.ipynb  The final workflow (13 sections)
│   └── experiments.ipynb      Archived, superseded experiments from the first submission
├── scripts/
│   ├── train.py               Train + evaluate + register a model version
│   ├── predict.py             Score a CSV
│   ├── walk_forward.py        Walk-forward validation
│   ├── monitor.py             Drift and performance check on recent data
│   ├── manage_models.py       List versions, promote / roll back, mirror to MLflow
│   ├── evidently_report.py    Visual data-drift report (Evidently)
│   ├── write_lockfile.py      Record exact package versions
│   └── make_sample_data.py    Small synthetic file for smoke tests
├── src/
│   ├── config.py              Loads the YAML config
│   ├── exceptions.py          Structured exception hierarchy
│   ├── logging_config.py      Logging setup
│   ├── data/                  loader, input validation, chronological splits
│   ├── features/              engineered features, ColumnTransformer
│   ├── models/                pipeline, train, evaluate, walk-forward, SHAP, registry, MLflow tracking
│   ├── inference/predict.py   load_model_bundle(), predict_fraud()
│   ├── api/                   FastAPI app and request/response schemas
│   └── monitoring/            PSI drift, performance comparison, service counters, Evidently report
├── tests/                     pytest suite (no dataset needed)
├── models/                    Versioned artifacts (created by training; not committed)
├── reports/                   Metrics and threshold tables per version (generated)
├── logs/                      Rotating log files (generated)
├── Dockerfile
├── private/                   Personal files kept beside the project (not committed)
├── requirements.txt           Full environment
├── requirements-tracking.txt  Optional: MLflow and Evidently
├── requirements-api.txt       Runtime only (used by the Docker image)
├── requirements.lock.txt      Exact versions of the environment the results came from
└── pyproject.toml
```

Training and inference are separate: `src/inference` and `src/api` never
import the training code or need the dataset.

## 1. Install

Developed and tested on Python 3.14 (CI and the Docker image use 3.14 too).

```bash
git clone <your-repo-url> financial-fraud-detection
cd financial-fraud-detection

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-tracking.txt   # optional: MLflow and Evidently
```

Core versions are pinned (NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.1,
XGBoost 3.4.1). `requirements.lock.txt` records every package of the
environment the committed results came from; `pip install -r
requirements.lock.txt` recreates it exactly. After changing your environment,
refresh it with `python scripts/write_lockfile.py` (use this rather than
`pip freeze >`, which writes UTF-16 in Windows PowerShell). Library versions
are also written into every model's `metadata.json`.

## 2. Check the installation (no dataset needed)

```bash
pytest
```

The tests train a small model on synthetic data in a temporary folder. They
cover input validation, features, training, thresholding, the registry,
save-and-reload consistency, monitoring, MLflow mirroring and the API. Tests
for MLflow and Evidently are skipped if those packages are not installed.
GitHub Actions runs the same suite on every push
(`.github/workflows/tests.yml`).

Optional end-to-end smoke run on synthetic data:

```bash
python scripts/make_sample_data.py --output data/processed/sample_transactions.csv
python scripts/train.py --data data/processed/sample_transactions.csv
```

Metrics from the synthetic file are meaningless; this only proves the
pipeline runs. Delete that model version before training on real data
(remove the folder under `models/` and `models/registry.json`).

## 3. Get the data

Dataset: <https://www.kaggle.com/datasets/ealaxi/paysim1> (about 470 MB,
6,362,620 rows).

```bash
# with the Kaggle CLI (needs ~/.kaggle/kaggle.json)
kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip
```

or download it in the browser and unzip into `data/raw/`. The expected file
is `data/raw/PS_20174392719_1491204439457_log.csv`. If yours has another
name, either rename it, change `data.raw_path` in `configs/config.yaml`, or
pass `--data path/to/file.csv`.

The loader validates the file and stops with a clear message if it is
missing, truncated or has the wrong columns.

## 4. Train

```bash
python scripts/train.py
```

What it does: loads and validates the data → splits chronologically (train
steps 1–520, validation 521–631, test 632–743) → fits the pipeline with
early stopping on validation log-loss → chooses the threshold on validation →
computes validation and test metrics → saves a new model version.

Outputs:

| Path | Content |
|---|---|
| `models/<version>/model.joblib` | Fitted pipeline and decision threshold |
| `models/<version>/metadata.json` | Metrics, threshold rule, config snapshot, dataset SHA-256, library versions, drift reference, artifact checksum |
| `models/registry.json` | Which version is production, and history |
| `reports/<version>/metrics.json` | Metrics and business-cost summary |
| `reports/<version>/threshold_analysis.csv` | Precision, recall, alerts and cost by threshold |
| `logs/training.log` | Training log |
| MLflow run + registered model version | If tracking is enabled and MLflow installed (section 8) |

Walk-forward validation (several time windows instead of one):

```bash
python scripts/walk_forward.py
python scripts/walk_forward.py --feature-set raw

# train the other feature set as a candidate, without replacing production
python scripts/train.py --feature-set raw --no-promote
```

### Reproducibility

Same data file + same `configs/config.yaml` + same library versions → same
model and metrics. The random seed is fixed in the config. Each model
records the dataset's SHA-256 and row count, the full config and the library
versions, so you can confirm you are reproducing the same thing.

## 5. Run the notebook

```bash
cd notebooks
jupyter notebook fraud_detection.ipynb
```

Run all cells from top to bottom (roughly 45–75 minutes; about ten XGBoost
fits on 6 million rows). To run it unattended:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_detection.ipynb --ExecutePreprocessor.timeout=-1
```
 The notebook imports the same `src/` code the
scripts use and registers a model version in `models/` at §11.

`experiments.ipynb` is an archive of superseded work and is not meant to be
re-run.

## 6. Predict

From Python:

```python
import pandas as pd
from src.inference.predict import load_model_bundle, predict_fraud

bundle = load_model_bundle()            # production version; load once
new = pd.DataFrame({
    "step": [700], "type": ["TRANSFER"], "amount": [500000],
    "oldbalanceOrg": [500000], "oldbalanceDest": [0],
})
print(predict_fraud(new, bundle))
```

From the command line:

```bash
python scripts/predict.py --input new_transactions.csv --output scored.csv
```

Inputs, outputs, validation rules and error types are specified in
`docs/MODEL_SPEC.md`.

## 7. Run the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Interactive documentation: <http://localhost:8000/docs>

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transactions": [{"transaction_id": "txn-1", "step": 700, "type": "TRANSFER",
       "amount": 500000, "oldbalanceOrg": 500000, "oldbalanceDest": 0}]}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Is the service up, and which model is loaded |
| `GET /model-info` | Version, threshold, features, recorded metrics |
| `POST /predict` | Score 1 to 1,000 transactions |
| `GET /metrics` | Requests, transactions scored, alert rate, errors, latency |
| `GET /monitoring/drift` | PSI of recent inputs against the training profile |

The model is loaded once at start-up. Set `FRAUD_API_KEY` to require an
`X-API-Key` header on everything except `/health`:

```bash
FRAUD_API_KEY=change-me uvicorn src.api.main:app --port 8000
```

### Docker

The image uses Python 3.14, the version the model was trained with. Train a
model first so that `models/` contains a version, then:

```bash
docker build -t fraud-detection-api .
docker run --rm -p 8000:8000 -e FRAUD_API_KEY=change-me fraud-detection-api

# in a second terminal
curl http://localhost:8000/health
```

To keep model files out of the image, delete the `COPY models/ models/` line
and mount them: `-v "$(pwd)/models:/app/models:ro"`.

## 8. Model versions and rollback

```bash
python scripts/manage_models.py list
python scripts/manage_models.py promote v20261113-141500   # roll back or promote
```

Every prediction includes `model_version`, so any decision can be traced to
the exact artifact, its metrics and the data it was trained on. Versions are
never overwritten. Restart the API after promoting.

### MLflow

With `requirements-tracking.txt` installed and `tracking.mlflow.enabled: true`
(the default), every new version is also logged to MLflow: parameters,
validation and test metrics, `metadata.json` and the model, registered as
`paysim-fraud-detector`. The production version carries the alias
`production`, and `manage_models.py promote` moves it, so a rollback changes
both registries. The API keeps serving from `models/` and never needs MLflow.

```bash
python scripts/manage_models.py sync-mlflow    # copy versions trained before MLflow was set up
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The MLflow database (`mlflow.db`) and artifacts (`mlruns/`) stay out of Git.

## 9. Monitoring

- **Live service:** `GET /metrics` and `GET /monitoring/drift`.
- **Batch:** `python scripts/monitor.py --data recent.csv` compares recent
  transactions with the training profile (Population Stability Index per
  feature). If the file has an `isFraud` column, it also compares precision
  and recall with the model's recorded test metrics. Exit code 2 signals an
  alert, so it can be scheduled.

PSI guide: below 0.10 stable, 0.10–0.25 investigate, above 0.25 the model
may no longer be valid. `step` always drifts because it is a clock, and is
reported as "expected".

- **Visual report:** `python scripts/evidently_report.py` writes an Evidently
  data-drift report to `reports/` comparing a training-period sample with the
  test period (or with `--current recent.csv`). Both sides are scored with
  the production model, so drift in the model's output appears next to
  drift in its inputs.

## Configuration

Everything is in `configs/config.yaml`. The most useful settings:

| Setting | Meaning |
|---|---|
| `data.raw_path` | Location of the CSV |
| `split.*` | Chronological boundaries |
| `features.active_set` | `engineered` (default: hour-of-day and amount-to-balance features instead of raw `step`) or `raw` (the first submission's feature set) |
| `model.class_weighting` | `none`, `sqrt` or `balanced` |
| `model.params` | XGBoost hyperparameters |
| `model.params.eval_metric` | Metric early stopping watches (`logloss`; see notebook §8.2 for why not `aucpr`) |
| `threshold.strategy` | `min_recall` (recall target) or `min_cost` (business cost) |
| `business_costs.*` | Cost assumptions; placeholders to be replaced |
| `validation.allow_negative_balances` | Business rule for overdrawn balances |
| `tracking.mlflow.*` | MLflow on/off, database, experiment and registered-model names |

Use another config file with `--config path.yaml` or the `FRAUD_CONFIG`
environment variable.

## Security and privacy

- Datasets, model artifacts, logs and secrets are excluded from Git
  (`.gitignore`). Do not commit financial data.
- Account identifiers (`nameOrig`, `nameDest`) are not loaded for modelling
  and the API rejects unknown fields.
- Logs record counts, model versions and error types only, never
  transaction values. Validation errors name the column and row position,
  not the value.
- `joblib.load` can execute code. Load only artifacts produced by this
  project. The loader verifies each artifact's SHA-256 against its metadata
  and refuses to load on a mismatch; keep `models/` in access-controlled
  storage.
- The API key is a minimal control for local use. A real deployment needs
  TLS, the organisation's authentication, rate limiting and retention rules.

## Limitations

1. PaySim is synthetic; fraud follows one scripted pattern.
2. The selected model is essentially one simulator rule. Its near-perfect
   test scores (recall 0.998, precision 1.000, no false alarms) come from
   PaySim fraud always taking the full balance; if fraudsters took 90% of the
   balance instead, it would catch 6% of them (notebook §8.4). They would not
   carry over to real transactions.
3. Fraud prevalence differs about 15-fold between training and test because
   legitimate volume collapses late in the data (notebook §5.6). Precision
   measured on the test period overstates precision at normal volume.
4. Scores sit near 0 or 1; calibration in the middle range is untested, so
   treat them as rankings, not probabilities (notebook §9.2).
5. No account-history features.
6. Business-cost figures are assumptions.

## Next steps

- Serve from MLflow's `production` alias instead of `models/`, once a shared
  MLflow server exists.
- Schedule `scripts/monitor.py` and the Evidently report, and add
  performance monitoring once confirmed fraud labels arrive.
- Probability calibration; velocity features; validation on real data.
