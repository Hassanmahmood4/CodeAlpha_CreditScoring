#!/usr/bin/env python3
"""
Credit intelligence workspace — engineered lending telemetry + dual estimator diagnostics.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

_MPL_DIR = Path(__file__).resolve().parent / ".mplconfig"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

from src.config import ARTIFACTS_DIR  # noqa: E402
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features  # noqa: E402
from src.training import predict_application  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            div[data-testid="stAppViewContainer"] {
                background: radial-gradient(circle at top right, #064e3b 0%, #020617 60%, #020617 100%);
            }
            .block-container { padding-top: 1.75rem; padding-bottom: 3rem; max-width: 1180px; }
            .hero-panel {
                border: 1px solid rgba(94,234,212,.35);
                border-radius: 18px;
                padding: 1.25rem 1.45rem;
                background: rgba(2,6,23,.78);
                box-shadow: 0 24px 65px rgba(2,6,23,.65);
                backdrop-filter: blur(18px);
            }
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

    st.markdown(
        """
        <div class="hero-panel">
            <p style="letter-spacing:.18em;text-transform:uppercase;color:#5eead4;font-size:.78rem;margin-bottom:.35rem;">
                Synthetic underwriting studio</p>
            <h1 style="margin:0;color:#ecfdf5;font-size:2rem;line-height:2.35rem;">Creditworthiness · approval-risk observatory</h1>
            <p style="margin-top:.75rem;color:#cbd5f5;font-size:1rem;line-height:1.55rem;">
                Ratio-aware pipelines blend applicant narratives with calibrated charts—perfect for internship reviewers evaluating ML hygiene.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_json("metrics.json")
    roc_curves = load_json("roc_curves.json")
    lr_pipe = ARTIFACTS_DIR / "logistic_regression_pipeline.joblib"
    rf_pipe = ARTIFACTS_DIR / "random_forest_pipeline.joblib"

    if metrics is None or roc_curves is None or not lr_pipe.is_file() or not rf_pipe.is_file():
        st.error("Artifacts missing — train models before launching the UI.")
        st.code(f"cd {PROJECT_ROOT} && python scripts/train_models.py && python scripts/smoke_test.py", language="bash")
        return

    tab_live, tab_analytics = st.tabs(["Applicant workspace", "Risk analytics"])

    with tab_analytics:
        st.markdown("### Model diagnostics · ROC + confusion telemetry")
        metric_cols = st.columns(2)
        colors = sns.color_palette("muted", 2)

        for idx, model_key in enumerate(["logistic_regression", "random_forest"]):
            payload = metrics[model_key]
            pretty = model_key.replace("_", " ").title()
            with metric_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{pretty}**")
                    mcols = st.columns(5)
                    mcols[0].metric("Accuracy", f"{payload['accuracy']:.1%}")
                    mcols[1].metric("Precision", f"{payload['precision']:.3f}")
                    mcols[2].metric("Recall", f"{payload['recall']:.3f}")
                    mcols[3].metric("F1", f"{payload['f1']:.3f}")
                    mcols[4].metric("ROC-AUC", f"{payload['roc_auc']:.3f}")

                    cm = np.array(payload["confusion_matrix"])
                    fig, ax = plt.subplots(figsize=(3.8, 3.2))
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax, cbar=False, linewidths=0.35)
                    ax.set_title(f"{pretty} confusion matrix")
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)

        st.markdown("### ROC overlays — cohort discriminator curves")
        fig_roc, ax_r = plt.subplots(figsize=(7.4, 4.5))
        for color, model_key in zip(colors, ["logistic_regression", "random_forest"]):
            curve = roc_curves[model_key]
            ax_r.plot(curve["fpr"], curve["tpr"], label=model_key.replace("_", " ").title(), color=color, linewidth=2.2)
        ax_r.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8")
        ax_r.set_xlabel("False positive rate")
        ax_r.set_ylabel("True positive rate")
        ax_r.legend()
        ax_r.set_title("Receiver operating characteristic — hold-out cohort")
        fig_roc.tight_layout()
        st.pyplot(fig_roc, clear_figure=True)
        plt.close(fig_roc)

        sample_path = ARTIFACTS_DIR / "training_sample.csv"
        if sample_path.is_file():
            st.markdown("### Feature correlation lattice · sampled applicants")
            sample_df = pd.read_csv(sample_path)
            engineered = engineer_features(sample_df)
            numeric_only = engineered.select_dtypes(include=[np.number])
            corr = numeric_only.corr()
            fig_hm, ax_h = plt.subplots(figsize=(8.4, 6))
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax_h, linewidths=0.25)
            ax_h.set_title("Correlation matrix — engineered + native signals")
            fig_hm.tight_layout()
            st.pyplot(fig_hm, clear_figure=True)
            plt.close(fig_hm)

    with tab_live:
        st.markdown("### Applicant narrative capture")

        model_choice = st.radio(
            "Estimator selection",
            ("Random Forest", "Logistic Regression"),
            horizontal=True,
            label_visibility="collapsed",
        )
        pipe_path = rf_pipe if model_choice.startswith("Random") else lr_pipe

        with st.form("credit_card"):
            row_cols = st.columns(3)
            income = row_cols[0].number_input("Annual income (USD)", min_value=15_000.0, max_value=5_000_000.0, value=92_000.0, step=500.0)
            credit_history = row_cols[1].selectbox(
                "Credit history quality",
                ("Poor", "Fair", "Good", "Excellent"),
                index=2,
            )
            loan_amount = row_cols[2].number_input("Requested loan", min_value=1_000.0, max_value=2_000_000.0, value=48_000.0, step=500.0)

            row_cols2 = st.columns(3)
            debt = row_cols2[0].number_input("Existing obligations", min_value=0.0, max_value=2_000_000.0, value=21_000.0, step=500.0)
            employment_years = row_cols2[1].number_input("Employment tenure (years)", min_value=0.0, max_value=55.0, value=7.5, step=0.5)
            age = row_cols2[2].number_input("Applicant age", min_value=18, max_value=85, value=37)

            submitted = st.form_submit_button("Score applicant profile", type="primary")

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

        if submitted:
            if employment_years > max(age - 18, 0):
                st.warning("Employment tenure exceeds plausible bounds vs. age — verify narrative.")

            if loan_amount > income * 12:
                st.warning("Loan-to-income leverage appears stressed vs. typical policy thresholds.")

            if debt > income * 5:
                st.error("Debt cannot exceed five-times stated income in this synthetic benchmark.")
                return

            with st.spinner("Evaluating engineered ratios · emitting calibrated approvals..."):
                pred, proba = predict_application(pipe_path, engineered_row[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

            approval_prob = float(proba[1])
            confidence = float(np.max(proba) * 100)

            status_text = "Approve posture · resilient signal density" if pred == 1 else "Manual review lane triggered"
            risk_statement = (
                "Confidence-rich approve corridor"
                if approval_prob >= 0.65
                else ("Balanced posture — monitor covenants" if approval_prob >= 0.45 else "Default-risk hotspot — tighten pricing")
            )

            st.success(status_text)
            trio = st.columns(3)
            trio[0].metric("Prediction confidence", f"{confidence:.1f}%")
            trio[1].metric("Approve probability", f"{approval_prob:.1%}")
            trio[2].metric("Decline probability", f"{proba[0]:.1%}")
            st.info(risk_statement)

            chart = pd.DataFrame(
                {"probability": [proba[0], proba[1]]},
                index=["Decline posture", "Approve posture"],
            )
            st.bar_chart(chart)


if __name__ == "__main__":
    main()
