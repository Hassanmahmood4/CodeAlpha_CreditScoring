#!/usr/bin/env python3
"""
Credit scoring: predict credit risk from tabular financial/applicant features.
Uses the German Credit Data (OpenML `credit-g`) — a standard benchmark for credit classification.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DATA_HOME = Path(__file__).resolve().parent / ".sklearn_data"


def load_german_credit():
    DATA_HOME.mkdir(parents=True, exist_ok=True)
    X, y = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True,
        return_X_y=True,
        parser="auto",
        data_home=str(DATA_HOME),
    )
    y = pd.factorize(y)[0]
    return X, y


def build_preprocess(X: pd.DataFrame):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    return pre


def main():
    parser = argparse.ArgumentParser(description="Train credit scoring models.")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    X, y = load_german_credit()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    preprocess = build_preprocess(X)

    models = {
        "logistic_regression": LogisticRegression(max_iter=5000, random_state=args.seed),
        "decision_tree": DecisionTreeClassifier(max_depth=8, random_state=args.seed),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=args.seed),
    }

    best_name, best_auc = None, -1.0

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocess), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_score = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        auc = roc_auc_score(y_test, y_score)

        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred, digits=4))

        if auc > best_auc:
            best_auc = auc
            best_name = name

        joblib.dump(pipe, ARTIFACTS / f"credit_{name}.joblib")

    print(f"\nBest model by ROC-AUC: {best_name} ({best_auc:.4f})")
    print(f"Artifacts saved under {ARTIFACTS}")


if __name__ == "__main__":
    main()
