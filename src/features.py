"""Model features + the sklearn pipeline shared by train.py, predict.py and monitor.py (v2).

The pipeline contains ALL preprocessing, so app/main.py only has to call model.predict(df)
with the 8 request fields.
"""
import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "rent_rs"
NUMERIC = ["distance_to_campus_km", "room_area_sqft", "sharing",
           "meals_per_day", "building_age_yr", "wifi_mbps"]
CATEGORICAL = ["furnishing", "locality"]
FEATURES = NUMERIC + CATEGORICAL          # exactly the POST /predict fields (PROBLEM.md §5)

# Canonical labels, as they appear in holdout_features.csv / later.csv
CANONICAL = {
    "furnishing": ["unfurnished", "semi", "full"],
    "locality": ["Sector East", "Sector West", "Market Side"],
}

MODELS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gbr": GradientBoostingRegressor,
    "hist_gbr": HistGradientBoostingRegressor,
}


def _key(v):
    return re.sub(r"[\s_\-\.]+", "", str(v).strip().lower())


def _to_canonical(value, levels):
    k = _key(value)
    keyed = {_key(level): level for level in levels}
    if k in keyed:
        return keyed[k]
    for lk, level in keyed.items():          # 'unf' -> unfurnished, 'semifurnished' -> semi
        if len(k) >= 3 and (lk.startswith(k) or k.startswith(lk)):
            return level
    return value


def normalize_categories(X):
    """Map any spelling ('Semi ', 'unf.', 'FULL') to the canonical label.
    Runs inside the pipeline, so training, holdout and the API all see the same labels."""
    X = pd.DataFrame(X).copy()
    for col, levels in CANONICAL.items():
        if col in X:
            X[col] = X[col].map(lambda v: _to_canonical(v, levels))
    return X


def build_pipeline(model_type, hp=None, seed=42):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    cls = MODELS[model_type]
    hp = dict(hp or {})
    if "random_state" in cls().get_params():
        hp.setdefault("random_state", seed)
    return Pipeline([
        ("normalize", FunctionTransformer(normalize_categories)),
        ("pre", pre),
        ("model", cls(**hp)),
    ])
