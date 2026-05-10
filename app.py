#!/usr/bin/env python3
"""
Streamlit credit intelligence console with engineered synthetic underwriting data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import ARTIFACTS_DIR
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features
from src.training import predict_application

PROJECT_ROOT = Path(__file__).resolve().parent


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.5rem; max-width: 1150px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_json(name: str) -> dict | None:
    path = ARTIFACTS_DIR / name
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.set_page_config(page_title="Credit Intelligence Hub", layout="wide")
    inject_styles()

    st.title("Creditworthiness & loan risk intelligence")
    st.caption(
        "Professional underwriting assistant powered by engineered tabular features, "
        "dual estimators, and transparent evaluation plots."
    )

    metrics = load_json("metrics.json")
    roc_curves = load_json("roc_curves.json")
    lr_pipe = ARTIFACTS_DIR / "logistic_regression_pipeline.joblib"
    rf_pipe = ARTIFACTS_DIR / "random_forest_pipeline.joblib"

    if metrics is None or roc_curves is None or not lr_pipe.is_file() or not rf_pipe.is_file():
        st.error("Artifacts missing — train models before launching the UI.")
        st.code(f"cd {PROJECT_ROOT} && python scripts/train_models.py", language="bash")
        return

    tab_live, tab_analytics = st.tabs(["Applicant workspace", "Risk analytics"])

    with tab_analytics:
        st.subheader("Model diagnostics")
        metric_cols = st.columns(2)
        colors = sns.color_palette("muted", 2)

        for idx, model_key in enumerate(["logistic_regression", "random_forest"]):
            payload = metrics[model_key]
            pretty = model_key.replace("_", " ").title()
            with metric_cols[idx]:
                st.markdown(f"**{pretty}**")
                mcols = st.columns(5)
                mcols[0].metric("Accuracy", f"{payload['accuracy']:.1%}")
                mcols[1].metric("Precision", f"{payload['precision']:.3f}")
                mcols[2].metric("Recall", f"{payload['recall']:.3f}")
                mcols[3].metric("F1", f"{payload['f1']:.3f}")
                mcols[4].metric("ROC-AUC", f"{payload['roc_auc']:.3f}")

                cm = np.array(payload["confusion_matrix"])
                fig, ax = plt.subplots(figsize=(3.5, 3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax, cbar=False)
                ax.set_title(f"{pretty} confusion matrix")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig, clear_figure=True)
                plt.close(fig)

        st.subheader("ROC overlays")
        fig_roc, ax_r = plt.subplots(figsize=(6, 4))
        for color, model_key in zip(colors, ["logistic_regression", "random_forest"]):
            curve = roc_curves[model_key]
            ax_r.plot(curve["fpr"], curve["tpr"], label=model_key.replace("_", " ").title(), color=color)
        ax_r.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8")
        ax_r.set_xlabel("False positive rate")
        ax_r.set_ylabel("True positive rate")
        ax_r.legend()
        ax_r.set_title("Receiver operating characteristic — hold-out cohort")
        st.pyplot(fig_roc, clear_figure=True)
        plt.close(fig_roc)

        sample_path = ARTIFACTS_DIR / "training_sample.csv"
        if sample_path.is_file():
            st.subheader("Portfolio correlations (numeric)")
            sample_df = pd.read_csv(sample_path)
            engineered = engineer_features(sample_df)
            numeric_cols = [c for c in engineered.columns if engineered[c].dtype != object]
            corr = engineered[numeric_cols].corr()
            fig_hm, ax_h = plt.subplots(figsize=(7, 5))
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax_h)
            ax_h.set_title("Correlation matrix — sampled applicants")
            st.pyplot(fig_hm, clear_figure=True)
            plt.close(fig_hm)

    with tab_live:
        st.subheader("Applicant intake")

        model_choice = st.radio(
            "Model ensemble member",
            ("Random Forest", "Logistic Regression"),
            horizontal=True,
        )
        pipe_path = rf_pipe if model_choice.startswith("Random") else lr_pipe

        row_cols = st.columns(3)
        income = row_cols[0].number_input("Annual income (USD)", min_value=10000.0, value=82000.0, step=1000.0)
        credit_history = row_cols[1].selectbox(
            "Credit history quality",
            ("Poor", "Fair", "Good", "Excellent"),
            index=2,
        )
        loan_amount = row_cols[2].number_input("Requested loan amount", min_value=1000.0, value=45000.0)

        row_cols2 = st.columns(3)
        debt = row_cols2[0].number_input("Existing debt load", min_value=0.0, value=22000.0)
        employment_years = row_cols2[1].number_input("Employment tenure (years)", min_value=0.0, value=7.0)
        age = row_cols2[2].number_input("Applicant age", min_value=18, max_value=80, value=37)

        applicant = pd.DataFrame(
            [
                {
                    "annual_income": income,
                    "loan_amount": loan_amount,
                    "existing_debt": debt,
                    "employment_years": employment_years,
                    "age": age,
                    "credit_history": credit_history,
                }
            ]
        )
        engineered_row = engineer_features(applicant)

        if st.button("Score applicant", type="primary"):
            pred, proba = predict_application(pipe_path, engineered_row[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
            approval_prob = float(proba[1])
            confidence = float(np.max(proba) * 100)

            status_text = "Likely creditworthy / approve lane" if pred == 1 else "Elevated risk — manual review"
            risk_statement = (
                "Loan approval confidence high"
                if approval_prob >= 0.65
                else ("Neutral underwriting posture" if approval_prob >= 0.45 else "High perceived default risk")
            )

            st.success(status_text)
            st.metric("Prediction confidence", f"{confidence:.1f}%")
            st.metric("Estimated approval probability", f"{approval_prob:.1%}")
            st.info(risk_statement)

            chart = pd.DataFrame(
                {"probability": [proba[0], proba[1]]},
                index=["Decline posture", "Approve posture"],
            )
            st.bar_chart(chart)


if __name__ == "__main__":
    main()
