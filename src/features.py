"""Feature engineering helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ratios used by credit desks for leverage diagnostics."""
    out = df.copy()
    income_floor = np.maximum(out["annual_income"], 500.0)
    out["debt_to_income"] = out["existing_debt"] / income_floor
    out["loan_to_income"] = out["loan_amount"] / income_floor
    out["liquidity_gap"] = (out["annual_income"] - out["existing_debt"]) / income_floor
    return out


NUMERIC_FEATURES = [
    "annual_income",
    "loan_amount",
    "existing_debt",
    "employment_years",
    "age",
    "debt_to_income",
    "loan_to_income",
    "liquidity_gap",
]

CATEGORICAL_FEATURES = ["credit_history"]
