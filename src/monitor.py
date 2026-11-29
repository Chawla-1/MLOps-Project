"""
Monitoring and Retraining module for MP141.
Computes Population Stability Index (PSI), group-level performance metrics,
evaluates model promotion criteria, and executes Stage 4 monitoring/retraining.

Run from the repo root:  python -m src.monitor
"""

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

from src.data_cleaning import clean_train
from src.features import FEATURES, NUMERIC, TARGET, build_pipeline
from src.predict import main as predict_holdout


def calculate_psi(
    expected: pd.Series,
    actual: pd.Series,
    num_bins: int = 10,
    epsilon: float = 1e-4
) -> float:
    """
    Compute Population Stability Index (PSI) between reference (expected)
    and target (actual) distributions using 10 quantile-based bins.
    
    Formula: PSI = sum((actual_% - expected_%) * ln(actual_% / expected_%))
    """
    # Clean nulls
    exp = expected.dropna().values
    act = actual.dropna().values

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    # Determine quantile bin edges from reference distribution
    percentiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(exp, percentiles)

    # Ensure strictly increasing edges to prevent duplicate bin errors
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    for i in range(1, len(bin_edges) - 1):
        if bin_edges[i] <= bin_edges[i - 1]:
            bin_edges[i] = bin_edges[i - 1] + 1e-5

    # Bin frequencies
    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    # Proportions with smoothing epsilon to avoid division by zero
    exp_pct = np.maximum(exp_counts / len(exp), epsilon)
    act_pct = np.maximum(act_counts / len(act), epsilon)

    # Normalize back to sum=1
    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)

    # Calculate PSI
    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(round(psi_val, 4))


def compute_features_psi(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_columns: List[str]
) -> Tuple[Dict[str, float], str]:
    """
    Compute PSI for each numeric feature and return all PSI values
    along with the name of the feature that drifted the most.
    """
    psi_dict: Dict[str, float] = {}

    for col in numeric_columns:
        if col in train_df.columns and col in later_df.columns:
            psi_dict[col] = calculate_psi(train_df[col], later_df[col], num_bins=10)

    most_drifted = max(psi_dict, key=psi_dict.get) if psi_dict else ""
    return psi_dict, most_drifted


def compute_mae_by_group(
    df: pd.DataFrame,
    group_col: str,
    y_true_col: str,
    y_pred: np.ndarray
) -> Tuple[Dict[str, float], str]:
    """
    Compute MAE separately for each group in group_col (e.g., locality)
    and return the worst-served group.
    """
    mae_by_group: Dict[str, float] = {}
    temp_df = df.copy()
    temp_df["_abs_err"] = np.abs(temp_df[y_true_col].values - y_pred)

    for group_name, group_data in temp_df.groupby(group_col):
        mae = float(group_data["_abs_err"].mean())
        mae_by_group[str(group_name)] = round(mae, 2)

    worst_group = max(mae_by_group, key=mae_by_group.get) if mae_by_group else ""
    return mae_by_group, worst_group


def evaluate_promotion(
    mae_v1: float,
    mae_v2: float,
    threshold: float = 0.10
) -> Tuple[str, float]:
    """
    Client's promotion rule: Promote v2 only if its MAE on the check dataset
    is at least 10% lower than v1's.
    
    Returns: ('promote' or 'keep', improvement_percentage)
    """
    if mae_v1 <= 0:
        return "keep", 0.0

    improvement = (mae_v1 - mae_v2) / mae_v1
    decision = "promote" if improvement >= threshold else "keep"
    return decision, float(round(improvement, 4))


def _load_params(path: str = "params.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_path(configured: Optional[str], fallbacks: List[str]) -> Path:
    candidates: List[str] = []
    if configured:
        candidates.append(configured)
    for fb in fallbacks:
        if fb not in candidates:
            candidates.append(fb)
    for candidate in candidates:
        p = Path(candidate)
        if p.exists():
            return p
    raise FileNotFoundError(f"None of the candidate paths exist: {candidates}")


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_later_by_date(
    later_df: pd.DataFrame,
    train_frac: float = 0.70,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically sort later.csv by date and split into train (70%) and check (30%)."""
    sort_cols = ["date", "record_id"] if "record_id" in later_df.columns else ["date"]
    sorted_df = later_df.sort_values(sort_cols, kind="stable").reset_index(drop=True)
    split_idx = int(train_frac * len(sorted_df))
    return sorted_df.iloc[:split_idx].copy(), sorted_df.iloc[split_idx:].copy()


def _ensure_local_experiment_artifact_location(tracking_uri: str, experiment_name: str) -> None:
    """If an existing SQLite MLflow experiment points to a missing foreign path, rebase it to ./mlruns/<id>."""
    if not tracking_uri.startswith("sqlite:///"):
        return
    db_path = Path(tracking_uri[len("sqlite:///"):])
    if not db_path.exists():
        return

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT experiment_id, artifact_location FROM experiments WHERE name = ?",
            (experiment_name,),
        ).fetchone()
        if row is None:
            return
        exp_id, artifact_location = row
        if artifact_location and artifact_location.startswith("file:"):
            raw_dir = artifact_location[len("file:"):].lstrip("/")
            if len(raw_dir) >= 2 and raw_dir[1] == ":":
                target_dir = Path(raw_dir)
            else:
                target_dir = Path(artifact_location[len("file:"):])
            if not target_dir.exists():
                local_dir = Path("mlruns") / str(exp_id)
                local_dir.mkdir(parents=True, exist_ok=True)
                local_uri = f"file:./mlruns/{exp_id}"
                conn.execute(
                    "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                    (local_uri, exp_id),
                )
                conn.commit()


def _load_v1_model(
    client: MlflowClient,
    reg_name: str,
    model_path: Path,
) -> Any:
    """Load v1 model from local MLflow artifact directory, registry v1, or model_path fallback."""
    try:
        mv1 = client.get_model_version(reg_name, "1")
        run = client.get_run(mv1.run_id)
        local_mlruns = Path("mlruns") / str(run.info.experiment_id) / str(mv1.run_id) / "artifacts" / "model"
        if local_mlruns.exists():
            return mlflow.sklearn.load_model(str(local_mlruns))
        return mlflow.sklearn.load_model(f"models:/{reg_name}/1")
    except Exception:
        return joblib.load(model_path)


def _format_yaml_scalar(value: Any) -> str:
    if isinstance(value, str):
        return value
    return str(value)


def update_findings_files(
    findings_path: Path,
    monitoring_data: Dict[str, Any],
    root_findings_path: Optional[Path] = None,
    champion_version: Optional[int] = None,
) -> None:
    """Update monitoring (and optionally tracking.champion_version) in reports/findings.yaml and sync root findings.yaml."""
    text = findings_path.read_text(encoding="utf-8")

    if champion_version is not None:
        head, sep, rest = text.partition("tracking:")
        if sep:
            block, sep2, tail = rest.partition("\nmonitoring:")
            block = re.sub(
                r"(\n[ \t]+champion_version:)[ \t]*[^\s#]*",
                rf"\g<1> {int(champion_version)}",
                block,
                count=1,
            )
            text = head + sep + block + sep2 + tail

    psi = monitoring_data["psi"]
    mae_by_group = monitoring_data["mae_by_group"]

    lines = [
        "monitoring:",
        "  psi:                     # cleaned train.csv vs later.csv, 10 bins",
    ]
    for col, val in psi.items():
        lines.append(f"    {col}: {val}")
    lines.append(f"  most_drifted_feature: {_format_yaml_scalar(monitoring_data['most_drifted_feature'])}")
    lines.append("  mae_by_group:            # v1 on later.csv, per value of locality")
    for grp, val in mae_by_group.items():
        lines.append(f"    '{grp}': {val}")
    lines.append(f"  worst_served_group: {_format_yaml_scalar(monitoring_data['worst_served_group'])}")
    lines.append(
        f"  mae_v1_on_check: {monitoring_data['mae_v1_on_check']}    "
        "# v1 on the last 30% of later.csv (by date)"
    )
    lines.append(
        f"  mae_v2_on_check: {monitoring_data['mae_v2_on_check']}    "
        "# v2 on the same rows"
    )
    lines.append(
        f"  decision: {monitoring_data['decision']}           "
        "# promote or keep"
    )
    monitoring_block = "\n".join(lines) + "\n"

    mon_idx = text.find("monitoring:")
    if mon_idx != -1:
        updated_text = text[:mon_idx] + monitoring_block
    else:
        updated_text = text.rstrip() + "\n\n" + monitoring_block

    findings_path.parent.mkdir(parents=True, exist_ok=True)
    findings_path.write_text(updated_text, encoding="utf-8")

    if root_findings_path is not None:
        root_findings_path.write_text(updated_text, encoding="utf-8")


def retrain_and_register_v2(
    combined_df: pd.DataFrame,
    later_check_df: pd.DataFrame,
    params: Dict[str, Any],
    data_sha: str,
) -> Dict[str, Any]:
    """Train candidate v2 pipelines with 5-fold CV, log to MLflow, and register best model as v2."""
    X_v2 = combined_df[FEATURES]
    y_v2 = combined_df[TARGET]
    X_check = later_check_df[FEATURES]
    y_check = later_check_df[TARGET]

    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment"]
    reg_name = params["mlflow"]["registered_model"]

    mlflow.set_tracking_uri(tracking_uri)
    _ensure_local_experiment_artifact_location(tracking_uri, experiment_name)
    mlflow.set_experiment(experiment_name)

    best: Optional[Dict[str, Any]] = None
    kf = KFold(n_splits=params["cv_folds"], shuffle=True, random_state=params["seed"])

    for run_name, cfg in params["experiments"].items():
        hp = cfg.get("params") or {}
        with mlflow.start_run(run_name=f"v2_{run_name}") as run:
            pipe = build_pipeline(cfg["model"], hp, params["seed"])
            scores = cross_val_score(pipe, X_v2, y_v2, cv=kf, scoring="neg_mean_absolute_error")
            cv_mae = float(-np.mean(scores))
            pipe.fit(X_v2, y_v2)

            check_preds = pipe.predict(X_check)
            check_mae = float(mean_absolute_error(y_check, check_preds))

            mlflow.log_params({
                "stage": "v2",
                "data_sha256": data_sha,
                "model_type": cfg["model"],
                "seed": params["seed"],
                "cv_folds": params["cv_folds"],
                "n_rows": len(X_v2),
                **hp,
            })
            mlflow.log_metric("mae", cv_mae)
            mlflow.log_metric("mae_v2_on_check", check_mae)
            info = mlflow.sklearn.log_model(
                pipe,
                artifact_path="model",
                serialization_format="cloudpickle",
            )

            print(f"v2_{run_name:12s} CV MAE = {cv_mae:,.2f} Rs | check MAE = {check_mae:,.2f} Rs")
            if best is None or cv_mae < best["cv_mae"]:
                best = {
                    "name": run_name,
                    "run_id": run.info.run_id,
                    "cv_mae": cv_mae,
                    "check_mae": check_mae,
                    "uri": info.model_uri,
                    "model": pipe,
                }

    mv = mlflow.register_model(best["uri"], reg_name)
    best["version"] = int(mv.version)
    return best


def run_monitoring(
    params_path: str = "params.yaml",
    root_findings_path: Optional[str] = "findings.yaml",
    threshold: float = 0.10,
) -> Dict[str, Any]:
    """Execute full Stage 4 monitoring, retraining, promotion evaluation, and findings sync."""
    params = _load_params(params_path)
    findings_path = Path(params.get("findings", "reports/findings.yaml"))
    model_path = Path(params.get("model_path", "models/model.joblib"))

    train_path = _resolve_path(
        params.get("data", {}).get("train"),
        ["data/raw/train.csv", "data/train.csv"],
    )
    later_path = _resolve_path(
        params.get("data", {}).get("later"),
        ["data/raw/later.csv", "data/later.csv"],
    )

    raw_train_df = pd.read_csv(train_path)
    clean_train_df = clean_train(raw_train_df, findings_path=str(findings_path))
    later_df = pd.read_csv(later_path)

    # 1. 10-bin PSI across all 6 numeric features (cleaned train vs later)
    psi_dict, most_drifted = compute_features_psi(clean_train_df, later_df, NUMERIC)

    # 2. Load v1 and compute per-locality MAE on later.csv
    tracking_uri = params["mlflow"]["tracking_uri"]
    reg_name = params["mlflow"]["registered_model"]
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    v1_model = _load_v1_model(client, reg_name, model_path)

    v1_later_preds = v1_model.predict(later_df[FEATURES])
    mae_by_group, worst_group = compute_mae_by_group(
        later_df,
        "locality",
        TARGET,
        v1_later_preds,
    )

    # 3. Deterministic date sort + 70/30 split of later.csv
    later_train, later_check = split_later_by_date(later_df, train_frac=0.70)

    # 4. Retrain v2 on cleaned train + first 70% of later.csv, log & register v2
    combined_df = pd.concat([clean_train_df, later_train], ignore_index=True)
    data_sha = _sha256_of(train_path)
    best_v2 = retrain_and_register_v2(combined_df, later_check, params, data_sha)

    # 5. Compare v1 and v2 on last 30% of later.csv and apply promotion rule
    v1_check_preds = v1_model.predict(later_check[FEATURES])
    mae_v1_on_check = round(float(mean_absolute_error(later_check[TARGET], v1_check_preds)), 2)
    mae_v2_on_check = round(float(best_v2["check_mae"]), 2)
    decision, improvement = evaluate_promotion(mae_v1_on_check, mae_v2_on_check, threshold=threshold)

    if decision == "promote":
        champion_version = best_v2["version"]
        client.set_registered_model_alias(reg_name, "champion", str(champion_version))
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_v2["model"], model_path)
    else:
        champion_version = 1
        client.set_registered_model_alias(reg_name, "champion", "1")

    monitoring_data = {
        "psi": psi_dict,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
    }

    update_findings_files(
        findings_path=findings_path,
        monitoring_data=monitoring_data,
        root_findings_path=Path(root_findings_path) if root_findings_path else None,
        champion_version=champion_version,
    )

    if decision == "promote":
        predict_holdout()

    return {
        "monitoring": monitoring_data,
        "improvement": improvement,
        "v2_best": {
            "name": best_v2["name"],
            "run_id": best_v2["run_id"],
            "version": best_v2["version"],
            "cv_mae": round(best_v2["cv_mae"], 4),
        },
        "champion_version": champion_version,
    }


def main() -> None:
    result = run_monitoring()
    mon = result["monitoring"]
    print("\n=== Stage 4 Monitoring Summary ===")
    print(f"PSI: {mon['psi']}")
    print(f"Most drifted feature: {mon['most_drifted_feature']}")
    print(f"MAE by group (v1 on later): {mon['mae_by_group']}")
    print(f"Worst served group: {mon['worst_served_group']}")
    print(
        f"Check MAE (last 30%): v1={mon['mae_v1_on_check']} vs "
        f"v2={mon['mae_v2_on_check']} (improvement={result['improvement']*100:.2f}%)"
    )
    print(
        f"Decision: {mon['decision']} | v2={result['v2_best']['name']} "
        f"(version {result['v2_best']['version']}) | @champion -> v{result['champion_version']}"
    )


if __name__ == "__main__":
    main()
