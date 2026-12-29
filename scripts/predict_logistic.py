"""Generate Kaggle predictions with the saved logistic regression pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "artifacts" / "logistic"


def main():
    model = joblib.load(OUTPUT_DIR / "model.joblib")
    test = pd.read_csv(PROJECT_DIR / "test.csv")
    probabilities = model.predict_proba(test.drop(columns=["id"]))[:, 1]
    if not np.isfinite(probabilities).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
        raise ValueError("Invalid predicted probabilities")
    submission = pd.DataFrame({"id": test["id"], "attrition": probabilities})
    output = OUTPUT_DIR / "submission.csv"
    submission.to_csv(output, index=False)
    print(f"Saved {len(submission):,} predictions to {output}")
    print(submission.head().to_string(index=False))
    print(f"Probability range: {probabilities.min():.6f} to {probabilities.max():.6f}")
    print(f"Mean probability: {probabilities.mean():.6f}")


if __name__ == "__main__":
    main()
