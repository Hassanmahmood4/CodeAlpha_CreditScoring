# CodeAlpha — Credit Scoring Model

Production-style Streamlit underwriting workspace paired with a reproducible synthetic lending portfolio, engineered ratios, and Random Forest / Logistic Regression pipelines reported with ROC curves and confusion matrices.

## Stack highlights

- Feature engineering: debt-to-income, loan-to-income, liquidity gap.
- Preprocessing: standardized numerics + one-hot encoded categorical credit tiers.
- Evaluation artifacts: accuracy, precision, recall, F1, ROC-AUC, ROC JSON for plotting, confusion matrices, sampled correlation heatmap.
- Dual-tab Streamlit UX (live applicant scoring vs analytics dashboards).

## Requirements

- Python 3.10+

## Setup

```bash
cd CodeAlpha_CreditScoring
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train models

```bash
python scripts/train_models.py
```

Artifacts land in `artifacts/` (`*_pipeline.joblib`, `metrics.json`, `roc_curves.json`, `training_sample.csv`, `feature_manifest.json`).

## Launch Streamlit

```bash
streamlit run app.py
```

Use **Applicant workspace** for predictions (creditworthiness / approval posture language) and **Risk analytics** for metrics and plots.

## QA automation

```bash
pip install -r requirements.txt
python scripts/train_models.py
python scripts/smoke_test.py
```

Matplotlib writes its cache to `.mplconfig/` within the repo (ignored by Git) for portability.

## Deployment checklist

- Bake training into CI/CD or ship precomputed `artifacts/`.
- `.streamlit/config.toml` controls UI branding for hosted Streamlit Cloud / container builds.

## GitHub

Target repository name: `CodeAlpha_CreditScoring`.

```bash
git remote add origin https://github.com/<your-user>/CodeAlpha_CreditScoring.git
git branch -M main
git push -u origin main
```
