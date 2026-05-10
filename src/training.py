"""Training/evaluation utilities with artifact export."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ARTIFACTS_DIR
from .data import synthesize_credit_portfolio
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features


def build_pipeline(estimator) -> Pipeline:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", encoder, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("prep", preprocessor), ("clf", estimator)])


def train_and_persist(random_state: int = 42, test_size: float = 0.25) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = synthesize_credit_portfolio(random_state=random_state)
    df = engineer_features(raw)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["approved"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    sample_path = ARTIFACTS_DIR / "training_sample.csv"
    df.sample(min(2000, len(df)), random_state=random_state).to_csv(sample_path, index=False)

    models = {
        "logistic_regression": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    metrics_payload: dict[str, dict] = {}
    roc_payload: dict[str, dict[str, list[float]]] = {}

    for name, est in models.items():
        pipe = build_pipeline(est)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_payload[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

        metrics_payload[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        joblib.dump(pipe, ARTIFACTS_DIR / f"{name}_pipeline.joblib")

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(ARTIFACTS_DIR / "roc_curves.json", "w", encoding="utf-8") as f:
        json.dump(roc_payload, f, indent=2)

    meta = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "label_definitions": {
            "approved": "Creditworthy / loan-friendly profile",
            "denied": "Higher perceived default risk",
        },
    }
    with open(ARTIFACTS_DIR / "feature_manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return metrics_payload


def predict_application(pipe_path: Path, row: pd.DataFrame) -> tuple[int, np.ndarray]:
    pipe = joblib.load(pipe_path)
    pred = pipe.predict(row)[0]
    proba = pipe.predict_proba(row)[0]
    return int(pred), proba
