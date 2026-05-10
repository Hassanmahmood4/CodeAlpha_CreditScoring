# CodeAlpha — Credit Scoring Model

Predict creditworthiness using classification on the German Credit Data benchmark from OpenML (`credit-g`). Models include logistic regression, decision trees, and random forest with one-hot encoding for categorical applicant attributes.

## Requirements

- Python 3.10+

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

First run downloads the dataset via OpenML (network required once). Training prints accuracy, precision, recall, F1, ROC-AUC, and saves fitted pipelines under `artifacts/`.

## Streamlit UI

```bash
streamlit run app.py
```

Pick a trained pipeline, adjust applicant fields (numeric and categorical tabs reflect the German Credit schema), then **Predict credit risk**. The first launch may download OpenML data while building the form.

## GitHub

Create a repository named `CodeAlpha_CreditScoring`, then:

```bash
git remote add origin https://github.com/<your-user>/CodeAlpha_CreditScoring.git
git branch -M main
git push -u origin main
```
