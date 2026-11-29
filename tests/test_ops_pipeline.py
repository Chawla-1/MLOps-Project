"""
Tests for CI, K8s specs, Logging, and Monitoring/Drift components.
These tests run without needing raw CSVs (self-contained fixtures).
"""

import io
import json
import logging
import os
import yaml
import numpy as np
import pandas as pd
import pytest

from src.logger import JSONFormatter, get_logger
from src.monitor import (
    calculate_psi,
    compute_features_psi,
    compute_mae_by_group,
    evaluate_promotion,
    run_monitoring,
    split_later_by_date,
    update_findings_files,
)


def test_k8s_deployment_spec():
    """Verify k8s/deployment.yaml matches problem requirements."""
    k8s_path = os.path.join(os.path.dirname(__file__), "..", "k8s", "deployment.yaml")
    assert os.path.exists(k8s_path), "k8s/deployment.yaml must exist"

    with open(k8s_path, "r", encoding="utf-8") as f:
        deploy = yaml.safe_load(f)

    assert deploy["metadata"]["name"] == "mp141-api"
    assert deploy["spec"]["replicas"] == 2

    container = deploy["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "mp141-api:1.0"
    assert container["ports"][0]["containerPort"] == 8000

    # Verify probes
    readiness = container["readinessProbe"]
    liveness = container["livenessProbe"]
    assert readiness["httpGet"]["path"] == "/health"
    assert liveness["httpGet"]["path"] == "/health"
    # Liveness probe must wait longer than readiness probe
    assert liveness["initialDelaySeconds"] > readiness["initialDelaySeconds"]


def test_k8s_service_spec():
    """Verify k8s/service.yaml matches problem requirements."""
    svc_path = os.path.join(os.path.dirname(__file__), "..", "k8s", "service.yaml")
    assert os.path.exists(svc_path), "k8s/service.yaml must exist"

    with open(svc_path, "r", encoding="utf-8") as f:
        svc = yaml.safe_load(f)

    assert svc["metadata"]["name"] == "mp141-svc"
    assert svc["spec"]["selector"]["app"] == "mp141-api"
    port_spec = svc["spec"]["ports"][0]
    assert port_spec["port"] == 80
    assert port_spec["targetPort"] == 8000


def test_json_logging_format():
    """Verify logger emits valid single-line JSON and redacts personal info."""
    logger = logging.getLogger("test_logger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    logger.propagate = False

    # Log record with extra fields
    record = logger.makeRecord(
        name="test_logger",
        level=logging.INFO,
        fn="",
        lno=0,
        msg="prediction generated",
        args=(),
        exc_info=None,
    )
    record.extra_info = {
        "prediction": 8500.0,
        "latency_ms": 12.4,
        "name": "Secret Person",  # Should be redacted
        "student_id": "12345"    # Should be redacted
    }
    logger.handle(record)

    output = stream.getvalue().strip()
    data = json.loads(output)
    assert data["level"] == "INFO"
    assert data["message"] == "prediction generated"
    assert data["prediction"] == 8500.0
    assert "name" not in data
    assert "student_id" not in data


def test_psi_calculation():
    """Test Population Stability Index with identical vs drifted distributions."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(loc=10, scale=2, size=1000))
    same = pd.Series(np.random.normal(loc=10, scale=2, size=1000))
    shifted = pd.Series(np.random.normal(loc=20, scale=2, size=1000))

    psi_same = calculate_psi(ref, same, num_bins=10)
    psi_shifted = calculate_psi(ref, shifted, num_bins=10)

    # Identical distributions should have very low PSI (< 0.1)
    assert psi_same < 0.10
    # Significantly drifted distribution should have high PSI (> 0.25)
    assert psi_shifted > 0.25


def test_promotion_rule():
    """Test model promotion decision logic (must improve by at least 10%)."""
    # 15% improvement -> promote
    decision, imp = evaluate_promotion(mae_v1=1000.0, mae_v2=850.0, threshold=0.10)
    assert decision == "promote"
    assert imp == 0.15

    # 5% improvement -> keep
    decision, imp = evaluate_promotion(mae_v1=1000.0, mae_v2=950.0, threshold=0.10)
    assert decision == "keep"
    assert imp == 0.05

    # Regression (worse) -> keep
    decision, imp = evaluate_promotion(mae_v1=1000.0, mae_v2=1050.0, threshold=0.10)
    assert decision == "keep"


def test_compute_features_psi_identifies_most_drifted():
    """Verify multi-column PSI computation and most_drifted_feature selection."""
    rng = np.random.default_rng(42)
    train_df = pd.DataFrame({
        "distance_to_campus_km": rng.normal(3.0, 0.5, 200),
        "building_age_yr": rng.normal(10.0, 2.0, 200),
        "wifi_mbps": rng.normal(100.0, 10.0, 200),
    })
    later_df = pd.DataFrame({
        "distance_to_campus_km": rng.normal(3.0, 0.5, 100),
        "building_age_yr": rng.normal(35.0, 2.0, 100),
        "wifi_mbps": rng.normal(100.0, 10.0, 100),
    })

    psi_dict, most_drifted = compute_features_psi(
        train_df,
        later_df,
        ["distance_to_campus_km", "building_age_yr", "wifi_mbps"],
    )

    assert set(psi_dict.keys()) == {"distance_to_campus_km", "building_age_yr", "wifi_mbps"}
    assert most_drifted == "building_age_yr"
    assert psi_dict["building_age_yr"] > 0.25


def test_compute_mae_by_group_identifies_worst_served():
    """Verify group-level MAE calculation and worst_served_group identification."""
    df = pd.DataFrame({
        "locality": ["Sector East", "Sector East", "Sector West", "Sector West", "Market Side"],
        "rent_rs": [8000.0, 9000.0, 10000.0, 12000.0, 7500.0],
    })
    y_pred = np.array([7900.0, 8900.0, 8000.0, 10000.0, 7000.0])

    mae_by_group, worst_group = compute_mae_by_group(df, "locality", "rent_rs", y_pred)

    assert mae_by_group == {
        "Market Side": 500.0,
        "Sector East": 100.0,
        "Sector West": 2000.0,
    }
    assert worst_group == "Sector West"


def test_split_later_by_date_is_deterministic_and_70_30():
    """Verify later.csv is sorted stably by date and split 70% train / 30% check."""
    df = pd.DataFrame({
        "record_id": [f"R{i:03d}" for i in range(10, 0, -1)],
        "date": [
            "2026-08-10", "2026-08-05", "2026-08-05", "2026-08-01", "2026-08-02",
            "2026-08-09", "2026-08-08", "2026-08-05", "2026-08-03", "2026-08-04",
        ],
        "rent_rs": np.arange(10, dtype=float),
    })

    later_train, later_check = split_later_by_date(df, train_frac=0.70)

    assert len(later_train) == 7
    assert len(later_check) == 3
    assert later_train["date"].max() <= later_check["date"].min()
    # Boundary rows on 2026-08-05 must be ordered deterministically by record_id
    combined = pd.concat([later_train, later_check], ignore_index=True)
    aug5_ids = combined.loc[combined["date"] == "2026-08-05", "record_id"].tolist()
    assert aug5_ids == sorted(aug5_ids)


def test_update_findings_files_syncs_reports_and_root(tmp_path):
    """Verify monitoring fields and champion_version sync cleanly to both findings files."""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    reports_file = reports_dir / "findings.yaml"
    root_file = tmp_path / "findings.yaml"

    reports_file.write_text(
        """group_id: "G094"
problem_id: "MP141"

data_issues:
  leaking_column:
    present: false
    column: null

tracking:
  experiment_name: mp141-rent
  best_run_id: abc123
  registered_model_name: mp141-rent-model
  champion_version: 1

monitoring:
  psi:
    distance_to_campus_km: null
  most_drifted_feature: null
  mae_by_group:
    'Sector East': null
  worst_served_group: null
  mae_v1_on_check: null
  mae_v2_on_check: null
  decision: null
""",
        encoding="utf-8",
    )

    monitoring_data = {
        "psi": {"distance_to_campus_km": 0.025},
        "most_drifted_feature": "distance_to_campus_km",
        "mae_by_group": {"Sector East": 1200.5},
        "worst_served_group": "Sector East",
        "mae_v1_on_check": 1500.0,
        "mae_v2_on_check": 900.0,
        "decision": "promote",
    }

    update_findings_files(
        findings_path=reports_file,
        monitoring_data=monitoring_data,
        root_findings_path=root_file,
        champion_version=2,
    )

    rep_parsed = yaml.safe_load(reports_file.read_text(encoding="utf-8"))
    root_parsed = yaml.safe_load(root_file.read_text(encoding="utf-8"))
    assert rep_parsed == root_parsed
    assert rep_parsed["tracking"]["champion_version"] == 2
    assert rep_parsed["tracking"]["best_run_id"] == "abc123"
    assert rep_parsed["monitoring"] == monitoring_data


def test_run_monitoring_end_to_end_synthetic(tmp_path, monkeypatch):
    """Verify full Stage 4 monitoring, v2 retraining, promotion, and artifact sync on synthetic data."""
    import joblib
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from src.features import FEATURES, TARGET, build_pipeline

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "predictions").mkdir()

    rng = np.random.default_rng(7)
    n_train = 60
    localities = np.array(["Sector East", "Sector West", "Market Side"] * (n_train // 3))
    furnishings = np.array(["unfurnished", "semi", "full"] * (n_train // 3))

    train_df = pd.DataFrame({
        "record_id": [f"R1{i:03d}" for i in range(n_train)],
        "date": pd.date_range("2026-01-01", periods=n_train, freq="D").strftime("%Y-%m-%d"),
        "distance_to_campus_km": rng.uniform(1.0, 6.0, n_train),
        "room_area_sqft": rng.uniform(120, 260, n_train),
        "sharing": rng.integers(1, 4, n_train),
        "meals_per_day": rng.integers(0, 4, n_train),
        "building_age_yr": rng.uniform(1, 15, n_train),
        "wifi_mbps": rng.uniform(30, 150, n_train),
        "furnishing": furnishings,
        "locality": localities,
    })
    train_df[TARGET] = (
        4000
        + 15 * train_df["room_area_sqft"]
        - 200 * train_df["distance_to_campus_km"]
        + rng.normal(0, 50, n_train)
    )
    train_df.to_csv(tmp_path / "data" / "raw" / "train.csv", index=False)

    # Shift later.csv: Sector West now carries a +4000 surcharge and building_age_yr drifted
    n_later = 40
    later_loc = np.array(["Sector East", "Sector West", "Market Side", "Sector West"] * (n_later // 4))
    later_furn = np.array(["semi", "full", "unfurnished", "semi"] * (n_later // 4))
    later_df = pd.DataFrame({
        "record_id": [f"R2{i:03d}" for i in range(n_later)],
        "date": pd.date_range("2026-07-01", periods=n_later, freq="D").strftime("%Y-%m-%d"),
        "distance_to_campus_km": rng.uniform(1.0, 6.0, n_later),
        "room_area_sqft": rng.uniform(120, 260, n_later),
        "sharing": rng.integers(1, 4, n_later),
        "meals_per_day": rng.integers(0, 4, n_later),
        "building_age_yr": rng.uniform(40, 70, n_later),
        "wifi_mbps": rng.uniform(30, 150, n_later),
        "furnishing": later_furn,
        "locality": later_loc,
    })
    later_df[TARGET] = (
        4000
        + 15 * later_df["room_area_sqft"]
        - 200 * later_df["distance_to_campus_km"]
        + np.where(later_df["locality"] == "Sector West", 4000.0, 0.0)
        + rng.normal(0, 50, n_later)
    )
    later_df.to_csv(tmp_path / "data" / "raw" / "later.csv", index=False)

    holdout_df = later_df.drop(columns=[TARGET]).head(12).copy()
    holdout_df["record_id"] = [f"R5{i:03d}" for i in range(len(holdout_df))]
    holdout_df.to_csv(tmp_path / "data" / "raw" / "holdout_features.csv", index=False)

    # Train & register v1 in tmp MLflow DB
    tracking_uri = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("mp141-rent")
    v1_pipe = build_pipeline("ridge", {"alpha": 1.0}, seed=42)
    v1_pipe.fit(train_df[FEATURES], train_df[TARGET])
    with mlflow.start_run(run_name="ridge") as v1_run:
        mlflow.log_params({"data_sha256": "synthetic"})
        mlflow.log_metric("mae", 50.0)
        info = mlflow.sklearn.log_model(v1_pipe, artifact_path="model", serialization_format="cloudpickle")
    mv1 = mlflow.register_model(info.model_uri, "mp141-rent-model")
    MlflowClient().set_registered_model_alias("mp141-rent-model", "champion", mv1.version)
    joblib.dump(v1_pipe, tmp_path / "models" / "model.joblib")

    (tmp_path / "params.yaml").write_text(
        """seed: 42
cv_folds: 2
data:
  train: data/raw/train.csv
  later: data/raw/later.csv
  holdout: data/raw/holdout_features.csv
findings: reports/findings.yaml
model_path: models/model.joblib
predictions_path: predictions/holdout_predictions.csv
mlflow:
  tracking_uri: sqlite:///mlflow.db
  experiment: mp141-rent
  registered_model: mp141-rent-model
experiments:
  ridge:
    model: ridge
    params: {alpha: 1.0}
  gbr:
    model: gbr
    params: {n_estimators: 80, learning_rate: 0.1, max_depth: 3}
""",
        encoding="utf-8",
    )

    findings_template = f"""group_id: "G094"
problem_id: "MP141"

data_issues:
  leaking_column:
    present: false
    column: null
  unit_mixup:
    present: false
    column: null
    group_value: null
    factor: null
  sentinel_value:
    present: false
    column: null
    value: null
    count: null
  duplicate_rows:
    present: false
    count: null
  stuck_sensor:
    present: false
    column: null
    start_date: null
    end_date: null
  target_typos:
    present: false
    count: null
  spelling_variants:
    present: false
    column: null
    true_levels: null

tracking:
  experiment_name: mp141-rent
  best_run_id: {v1_run.info.run_id}
  registered_model_name: mp141-rent-model
  champion_version: 1

monitoring:
  psi:
    distance_to_campus_km: null
    room_area_sqft: null
    sharing: null
    meals_per_day: null
    building_age_yr: null
    wifi_mbps: null
  most_drifted_feature: null
  mae_by_group:
    'Sector East': null
    'Sector West': null
    'Market Side': null
  worst_served_group: null
  mae_v1_on_check: null
  mae_v2_on_check: null
  decision: null
"""
    (tmp_path / "reports" / "findings.yaml").write_text(findings_template, encoding="utf-8")
    (tmp_path / "findings.yaml").write_text(findings_template, encoding="utf-8")

    result = run_monitoring()

    assert result["monitoring"]["most_drifted_feature"] == "building_age_yr"
    assert result["monitoring"]["worst_served_group"] == "Sector West"
    assert result["monitoring"]["decision"] == "promote"
    assert result["champion_version"] == 2

    rep = yaml.safe_load((tmp_path / "reports" / "findings.yaml").read_text(encoding="utf-8"))
    root = yaml.safe_load((tmp_path / "findings.yaml").read_text(encoding="utf-8"))
    assert rep == root
    assert rep["tracking"]["champion_version"] == 2
    assert all(v is not None for v in rep["monitoring"]["psi"].values())
    assert all(v is not None for v in rep["monitoring"]["mae_by_group"].values())

    preds = pd.read_csv(tmp_path / "predictions" / "holdout_predictions.csv")
    assert list(preds.columns) == ["record_id", "prediction"]
    assert list(preds["record_id"]) == list(holdout_df["record_id"])
    assert preds["prediction"].isna().sum() == 0

    client = MlflowClient()
    versions = client.search_model_versions("name='mp141-rent-model'")
    assert len(versions) == 2
    champ = client.get_model_version_by_alias("mp141-rent-model", "champion")
    assert int(champ.version) == 2
