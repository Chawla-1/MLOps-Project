# Group G094 — MP141: PG Room Rent (Patna)

SCSE3040 MLOps Mini Project for **Patna Student Housing Board** — predicting fair monthly PG room rent (`rent_rs`) in Patna.

## Group Details

- **Group ID:** `G094`
- **Problem ID:** `MP141`
- **Course:** SCSE3040 MLOps
- **Faculty:** Dr. Gaurav Tripathi (Batch 61)

### Members

| Enrolment No. | Name | Role |
|---|---|---|
| `S24CSEU0830` | Devansh Khanna | Data Engineering & Quality Lead |
| `S24CSEU2272` | Manya Chaudhary | ML Modeling & Registry Lead |
| `S24CSEU2598` | Vinayak Mishra | API & Service Lead |
| `S24CSEU2034` | Aaryan Chawla | CI/CD, Monitoring & Ops Lead |

## Repository Layout

- `data/raw/` — DVC-tracked datasets (`train.csv.dvc`, `later.csv.dvc`) and `holdout_features.csv`
- `src/` — Data inspection, cleaning, feature engineering, training, prediction, JSON logging, and drift monitoring
- `app/` — FastAPI service (`POST /predict`, `GET /health`) with Pydantic validation
- `tests/` — Pytest test suite (`TestClient` API tests + ops/monitoring tests)
- `k8s/` — Kubernetes Deployment (`mp141-api`) and Service (`mp141-svc`) manifests
- `Dockerfile` & `.dockerignore` — Container build (`mp141-api:1.0`)
- `.github/workflows/ci.yml` — GitHub Actions CI running `pytest` on push
- `mlflow.db` — MLflow SQLite tracking & model registry (`@champion`)
- `reports/findings.yaml` — Data quality, tracking, and monitoring findings
- `predictions/holdout_predictions.csv` — Final holdout predictions (`record_id,prediction`)

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
