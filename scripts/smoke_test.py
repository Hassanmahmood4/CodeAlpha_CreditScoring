#!/usr/bin/env python3
"""Train (if needed) and exercise credit pipelines."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR  # noqa: E402
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features  # noqa: E402
from src.training import predict_application, train_and_persist  # noqa: E402


def main() -> None:
    lr = ARTIFACTS_DIR / "logistic_regression_pipeline.joblib"
    if not lr.is_file():
        train_and_persist()

    applicant = pd.DataFrame(
        [
            {
                "annual_income": 85_000.0,
                "loan_amount": 40_000.0,
                "existing_debt": 18_000.0,
                "employment_years": 8.0,
                "age": 38,
                "credit_history": "Good",
            }
        ]
    )
    row = engineer_features(applicant)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    pred, proba = predict_application(lr, row)
    assert pred in (0, 1)
    assert abs(proba.sum() - 1.0) < 1e-3
    print(f"smoke_ok pred={pred} proba={proba.round(4).tolist()}")


if __name__ == "__main__":
    main()
