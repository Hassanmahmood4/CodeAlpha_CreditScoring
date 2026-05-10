#!/usr/bin/env python3
"""
Train Random Forest + Logistic Regression pipelines on the engineered synthetic portfolio.

Usage:

    python scripts/train_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training import train_and_persist  # noqa: E402


def main() -> None:
    metrics = train_and_persist()
    for name, payload in metrics.items():
        print(
            f"{name}: accuracy={payload['accuracy']:.3f} "
            f"precision={payload['precision']:.3f} recall={payload['recall']:.3f} "
            f"f1={payload['f1']:.3f} roc_auc={payload['roc_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
