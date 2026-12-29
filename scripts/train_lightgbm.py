"""Train a LightGBM baseline and produce a competition submission."""

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "lightgbm"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    y = train["attrition"].map({"No": 0, "Yes": 1})
    X = train.drop(columns=["id", "attrition"])
    T = test.drop(columns="id").loc[:, X.columns].copy()
    for col in X.select_dtypes(include=["object", "str", "category", "bool"]).columns:
        X[col] = X[col].astype("category")
        T[col] = pd.Categorical(T[col], categories=X[col].cat.categories)

    a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    params = dict(objective="binary", metric="auc", learning_rate=0.03,
                  num_leaves=15, min_child_samples=80, colsample_bytree=0.85,
                  subsample=0.85, subsample_freq=1, reg_lambda=2.0,
                  n_jobs=10, random_state=42, verbosity=-1)
    model = lgb.LGBMClassifier(n_estimators=3000, **params)
    model.fit(a, ya, eval_set=[(b, yb)], callbacks=[lgb.early_stopping(120), lgb.log_evaluation(100)])
    p = model.predict_proba(b)[:, 1]
    score = roc_auc_score(yb, p)
    best = model.best_iteration_
    pd.DataFrame({"id": train.loc[b.index, "id"], "target": yb, "prediction": p}).to_csv(OUT / "validation.csv", index=False)
    model.booster_.save_model(str(OUT / "validation_model.txt"))
    print(f"Validation AUC: {score:.6f}; best iteration: {best}", flush=True)
    final = lgb.LGBMClassifier(n_estimators=best, **params)
    final.fit(X, y)
    final.booster_.save_model(str(OUT / "model.txt"))
    sub = pd.DataFrame({"id": test["id"], "attrition": final.predict_proba(T)[:, 1]})
    sub.to_csv(OUT / "submission.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps({"validation_roc_auc": score, "best_iteration": best, "params": params}, indent=2))
    print(f"Submission saved to {OUT / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
