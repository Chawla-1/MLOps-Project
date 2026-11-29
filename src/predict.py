"""Final prediction with the @champion model from the MLflow registry.
Writes predictions/holdout_predictions.csv with exactly: record_id,prediction

Run from the repo root (after train.py, and after monitor.py if v2 was promoted):
    python -m src.predict
"""
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from src.features import FEATURES


def main():
    with open("params.yaml") as f:
        p = yaml.safe_load(f)

    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    uri = f"models:/{p['mlflow']['registered_model']}@champion"
    model = mlflow.sklearn.load_model(uri)

    hold = pd.read_csv(p["data"]["holdout"])
    preds = model.predict(hold[FEATURES])   # holdout is clean; the pipeline normalizes labels

    out = pd.DataFrame({"record_id": hold["record_id"], "prediction": preds.round(2)})
    assert len(out) == len(hold) and out["record_id"].is_unique
    Path(p["predictions_path"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p["predictions_path"], index=False)
    print(f"Used {uri}; wrote {len(out)} rows to {p['predictions_path']}")


if __name__ == "__main__":
    main()
