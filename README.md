# G162 — MP279: Ration Shop Distribution (Surat)

SCSE3040 MLOps Mini Project for the **Surat Food and Civil Supplies Office** — predicting daily `grain_kg` distributed by fair price (ration) shops so stock can be replenished in time.

## Group Information

- **Group ID:** G162
- **Problem ID:** MP279
- **Faculty:** Ravi Pratap (Batch 79)

### Team Members

| Enrolment No. | Name / GitHub Handle | Role |
|---|---|---|
| `S24CSEU0861` | DIKSHANT. (`Dikshantsidhu`) | Data Lead |
| `S24CSEU0946` | vanshdhingra | Model Lead |
| `S24CSEU0890` | BhaveshUpadhyay | Service Lead |
| `S24CSEU0758` | HIMANSHUYADAV (`1himanshuyadav666`) | Ops Lead |

## Project Structure

```text
├── README.md
├── requirements.txt
├── params.yaml
├── Dockerfile
├── .dockerignore
├── app/
│   ├── __init__.py
│   └── main.py                    # FastAPI prediction service (/health, /predict)
├── data/
│   └── raw/
│       ├── train.csv.dvc          # DVC-tracked training data (Jan–Jun 2026)
│       ├── later.csv.dvc          # DVC-tracked later data (Jul–Aug 2026)
│       └── holdout_features.csv   # Holdout features (Sep 2026)
├── src/
│   └── mp279/
│       ├── __init__.py
│       ├── config.py              # Loads params.yaml via yaml.safe_load
│       ├── data_checks.py         # Automated detection of the 7 data issues
│       ├── cleaning.py            # Reproducible data cleaning pipeline
│       ├── train.py               # Model training, MLflow tracking & registry
│       ├── predict.py             # Holdout predictions using @champion
│       ├── monitoring.py          # PSI drift detection & per-block MAE evaluation
│       └── retrain.py             # Chronological v2 retraining & 8% promotion rule
├── k8s/
│   ├── deployment.yaml            # Kubernetes Deployment (mp279-api, 4 replicas)
│   └── service.yaml               # Kubernetes Service (mp279-svc, 80 -> 8000)
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI running pytest on push
├── tests/
│   ├── test_api.py
│   ├── test_data_checks.py
│   ├── test_cleaning.py
│   ├── test_training.py
│   ├── test_predict.py
│   └── test_monitoring_retrain.py
├── models/
│   └── model.joblib               # Exported @champion model artifact
├── mlflow.db                      # MLflow tracking & model registry SQLite DB
├── reports/
│   └── findings.yaml              # Structured findings for marking
└── predictions/
    └── holdout_predictions.csv    # Holdout predictions (record_id,prediction)
```

## Setup & Usage (Data Pipeline)

1. Create a Python 3.12 virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Pull DVC-tracked raw datasets (when working from a fresh clone with remote storage configured) or verify local `.dvc` files:
   ```bash
   dvc status
   ```

3. Run the seven data quality checks on `data/raw/train.csv`:
   ```bash
   PYTHONPATH=src python -m mp279.data_checks
   ```

4. Run the data cleaning pipeline to generate `data/processed/train_cleaned.csv`:
   ```bash
   PYTHONPATH=src python -m mp279.cleaning
   ```

5. Run unit tests (uses synthetic in-memory DataFrames; does not require raw CSVs):
   ```bash
   PYTHONPATH=src pytest -v
   ```

## Setup & Usage (Model Pipeline)

1. Train candidate models, log all runs to `mlflow.db`, register v1 with alias `@champion`, and export `models/model.joblib`:
   ```bash
   PYTHONPATH=src python -m mp279.train
   ```

2. Generate `predictions/holdout_predictions.csv` using the registered `@champion` model:
   ```bash
   PYTHONPATH=src python -m mp279.predict
   ```

## Setup & Usage (Prediction Service & Docker)

1. Run the FastAPI service locally:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   - `GET /health` returns `{"status": "ok", "model_loaded": true}`.
   - `POST /predict` accepts the 8 shop features (`cards_attached`, `working_hours`, `biometric_failures`, `temp_c`, `stock_kg_morning`, `days_to_month_end`, `shop_area`, `block`) and enforces `temp_c <= 80` and `working_hours >= 1.5` (returning HTTP 422 on invalid input).

2. Build and run the Docker container:
   ```bash
   docker build -t mp279-api:1.0 .
   docker run -p 8000:8000 mp279-api:1.0
   ```

## Setup & Usage (Ops, Monitoring & Retraining)

1. Compute numeric PSI drift (`train.csv` vs `later.csv`) and v1 MAE by `block`:
   ```bash
   PYTHONPATH=src python -m mp279.monitoring
   ```

2. Retrain v2 on cleaned `train.csv` + first 70% of `later.csv` (sorted by date), compare against v1 on the last 30%, apply the 8% promotion rule, and register v2 in MLflow:
   ```bash
   PYTHONPATH=src python -m mp279.retrain
   ```

3. Kubernetes manifests (`k8s/deployment.yaml` and `k8s/service.yaml`) define `mp279-api` (4 replicas, image `mp279-api:1.0`, `/health` readiness & liveness probes) and `mp279-svc` (`80 -> 8000`). GitHub Actions CI (`.github/workflows/ci.yml`) runs `pytest` on every push.
