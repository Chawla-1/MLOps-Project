"""v1 training: clean train.csv, run every experiment in params.yaml, track in MLflow (SQLite),
register the best model as @champion, save models/model.joblib, fill findings.yaml -> tracking.

Run from the repo root:  python -m src.train
"""
import hashlib
import re
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.model_selection import KFold, cross_val_score

from src.data_cleaning import clean_train
from src.features import FEATURES, TARGET, build_pipeline


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_clean_train(p):
    df = clean_train(pd.read_csv(p["data"]["train"]), findings_path=p["findings"])
    return df[FEATURES], df[TARGET]


def cv_mae(pipe, X, y, folds, seed):
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error")
    return float(-np.mean(scores))


def write_tracking(findings_path, values):
    """Fill only the tracking: keys, keeping every comment and every other section."""
    text = open(findings_path).read()
    head, sep, rest = text.partition("tracking:")
    block, sep2, tail = rest.partition("\nmonitoring:")
    for key, val in values.items():
        block = re.sub(rf"(\n[ \t]+{key}:)[ \t]*[^\s#]*", rf"\g<1> {val}", block, count=1)
    open(findings_path, "w").write(head + sep + block + sep2 + tail)


def main():
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])

    data_sha = sha256_of(p["data"]["train"])
    X, y = load_clean_train(p)
    print(f"Clean training rows: {len(X)}")

    best = None
    for run_name, cfg in p["experiments"].items():
        hp = cfg.get("params") or {}
        with mlflow.start_run(run_name=run_name) as run:
            pipe = build_pipeline(cfg["model"], hp, p["seed"])
            mae = cv_mae(pipe, X, y, p["cv_folds"], p["seed"])
            pipe.fit(X, y)                       # final model uses all clean rows

            mlflow.log_params({"data_sha256": data_sha, "model_type": cfg["model"],
                               "seed": p["seed"], "cv_folds": p["cv_folds"],
                               "n_rows": len(X), **hp})
            mlflow.log_metric("mae", mae)
            info = mlflow.sklearn.log_model(pipe, artifact_path="model",
                                            serialization_format="cloudpickle")

            print(f"{run_name:15s} CV MAE = {mae:,.2f} Rs")
            if best is None or mae < best["mae"]:
                best = {"name": run_name, "run_id": run.info.run_id, "mae": mae,
                        "uri": info.model_uri, "model": pipe}

    reg_name = p["mlflow"]["registered_model"]
    mv = mlflow.register_model(best["uri"], reg_name)
    MlflowClient().set_registered_model_alias(reg_name, "champion", mv.version)

    Path(p["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], p["model_path"])

    write_tracking(p["findings"], {
        "experiment_name": p["mlflow"]["experiment"],
        "best_run_id": best["run_id"],
        "registered_model_name": reg_name,
        "champion_version": mv.version,
    })

    print(f"\nBest: {best['name']}  CV MAE={best['mae']:,.2f}  run_id={best['run_id']}")
    print(f"Registered {reg_name} v{mv.version} -> @champion")
    print(f"Saved {p['model_path']} and filled tracking in {p['findings']}")


if __name__ == "__main__":
    main()
