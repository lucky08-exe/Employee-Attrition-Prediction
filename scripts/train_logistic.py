"""Train a basic logistic regression baseline on the competition training data."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(PROJECT_DIR / "train.csv")
    y = data["attrition"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected or missing attrition labels")
    X = data.drop(columns=["attrition", "id"])
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = [col for col in X_train.columns if col not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=300, random_state=42)),
    ])
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_valid)[:, 1]
    metrics = {
        "model": "LogisticRegression",
        "train_rows": len(X_train),
        "validation_rows": len(X_valid),
        "validation_roc_auc": float(roc_auc_score(y_valid, probabilities)),
        "random_state": 42,
        "validation_fraction": 0.2,
    }
    output = PROJECT_DIR / "artifacts" / "logistic"
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model and metrics to {output}")


if __name__ == "__main__":
    main()
