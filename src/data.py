"""Synthetic applicants dataset with realistic correlations."""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthesize_credit_portfolio(n_samples: int = 12_000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate labeled applicants.

    Labels encode **approval / creditworthiness** where ``1`` indicates an approved profile.
    """
    rng = np.random.default_rng(random_state)
    age = rng.integers(22, 71, size=n_samples)
    income = rng.lognormal(mean=11.0, sigma=0.45, size=n_samples) * 800.0
    employment_years = np.minimum(rng.integers(0, 36, size=n_samples), np.maximum(age - 18, 0))
    loan_amount = rng.uniform(3_000.0, 180_000.0, size=n_samples)
    existing_debt = rng.uniform(0.0, 95_000.0, size=n_samples)

    histories = np.array(["Poor", "Fair", "Good", "Excellent"])
    credit_history = rng.choice(histories, size=n_samples, p=[0.12, 0.28, 0.38, 0.22])

    history_weight = np.vectorize({"Poor": -2.4, "Fair": -0.9, "Good": 0.9, "Excellent": 2.1}.get)(
        credit_history
    )

    latent = (
        5.5e-6 * income
        - 6.5e-6 * loan_amount
        - 5.5e-6 * existing_debt
        + 0.11 * employment_years
        - 0.03 * age
        + history_weight
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    # Median split yields a balanced supervisory signal while preserving feature correlations.
    threshold = np.median(latent)
    approved = (latent >= threshold).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "annual_income": income,
            "employment_years": employment_years.astype(float),
            "loan_amount": loan_amount,
            "existing_debt": existing_debt,
            "credit_history": credit_history,
            "approved": approved,
        }
    )
