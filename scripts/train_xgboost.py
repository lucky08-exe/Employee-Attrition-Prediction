"""Compare XGBoost with LightGBM on the shared holdout and blend submissions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "xgboost"
LGB = ROOT / "artifacts" / "lightgbm"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    y = train.attrition.map({"No": 0, "Yes": 1})
    X = train.drop(columns=["id", "attrition"])
    T = test.drop(columns="id").loc[:, X.columns].copy()
    for col in X.select_dtypes(include=["object", "str", "category", "bool"]).columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype("int8")
            T[col] = T[col].astype("int8")
            continue
        X[col] = X[col].astype("category")
        T[col] = pd.Categorical(T[col], categories=X[col].cat.categories)
    a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                  enable_categorical=True, max_depth=4, learning_rate=0.035,
                  subsample=0.85, colsample_bytree=0.85, reg_lambda=3,
                  n_jobs=10, random_state=42)
    model = XGBClassifier(n_estimators=2500, early_stopping_rounds=120, **params)
    model.fit(a, ya, eval_set=[(b, yb)], verbose=100)
    p = model.predict_proba(b)[:, 1]
    best = model.best_iteration + 1
    score = roc_auc_score(yb, p)
    print(f"XGBoost validation AUC: {score:.6f}, trees: {best}", flush=True)
    ids = train.loc[b.index, "id"].to_numpy()
    lgb = pd.read_csv(LGB / "validation.csv").set_index("id").loc[ids, "prediction"].to_numpy()
    scores = [(float(w), float(roc_auc_score(yb, w*p + (1-w)*lgb))) for w in np.linspace(0, 1, 11)]
    weight, blend_score = max(scores, key=lambda item: item[1])
    pd.DataFrame({"id": ids, "target": yb.to_numpy(), "prediction": p}).to_csv(OUT / "validation.csv", index=False)
    final = XGBClassifier(n_estimators=best, **params)
    final.fit(X, y, verbose=False)
    final.save_model(OUT / "model.ubj")
    pred = final.predict_proba(T)[:, 1]
    sub = pd.DataFrame({"id": test.id, "attrition": pred})
    sub.to_csv(OUT / "submission.csv", index=False)
    lgb_test = pd.read_csv(LGB / "submission.csv").set_index("id").loc[test.id, "attrition"].to_numpy()
    sub["attrition"] = weight * pred + (1-weight) * lgb_test
    sub.to_csv(OUT / "blend_submission.csv", index=False)
    metrics = dict(xgboost_auc=score, best_trees=best, xgboost_weight=weight,
                   blend_auc=blend_score, weight_scores=scores)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
