#!/usr/bin/env python3
"""Streamlit UI for German credit scoring using trained sklearn pipelines."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train import load_german_credit

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


@st.cache_resource
def reference_frame() -> pd.DataFrame:
    X, _ = load_german_credit()
    return X


def list_models() -> list[str]:
    if not ARTIFACTS.is_dir():
        return []
    out = []
    for p in ARTIFACTS.glob("credit_*.joblib"):
        out.append(p.stem.removeprefix("credit_"))
    return sorted(out)


def build_applicant_row(X_ref: pd.DataFrame) -> pd.DataFrame:
    row: dict[str, object] = {}
    numeric_cols = X_ref.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X_ref.columns if c not in numeric_cols]

    st.subheader("Applicant attributes")
    tabs = st.tabs(["Numeric", "Categorical"])
    with tabs[0]:
        for col in numeric_cols:
            m = pd.to_numeric(X_ref[col], errors="coerce").median()
            med = float(m) if pd.notna(m) else 0.0
            row[col] = st.number_input(col, value=med, format="%.6g", key=f"n_{col}")
    with tabs[1]:
        for col in categorical_cols:
            choices = sorted(X_ref[col].astype(str).unique().tolist())
            row[col] = st.selectbox(col, choices, key=f"c_{col}")

    ordered = pd.DataFrame([row])
    return ordered[X_ref.columns]


def main():
    st.set_page_config(page_title="Credit scoring", layout="wide")
    st.title("Credit scoring demo")
    st.caption("German Credit (`credit-g`) benchmark. Train pipelines first: `python train.py`.")

    models = list_models()
    if not models:
        st.warning(f"No pipelines in `{ARTIFACTS}`. Run training, then refresh.")
        st.code("python train.py", language="bash")
        return

    model_name = st.selectbox("Model", models)

    try:
        X_ref = reference_frame()
    except Exception as e:
        st.error(f"Could not load reference data (network/OpenML): {e}")
        return

    row_df = build_applicant_row(X_ref)

    if st.button("Predict credit risk", type="primary"):
        pipe = joblib.load(ARTIFACTS / f"credit_{model_name}.joblib")
        pred = pipe.predict(row_df)[0]
        proba = pipe.predict_proba(row_df)[0]

        label_a = "lower risk (class 0)"
        label_b = "higher risk (class 1)"
        st.success(f"Predicted class: **{int(pred)}** — {label_a if pred == 0 else label_b}")

        chart = pd.DataFrame(
            {"probability": proba},
            index=[label_a, label_b],
        )
        st.bar_chart(chart)


if __name__ == "__main__":
    main()
