"""Fit a spline logistic model and a LightGBM correction on its log odds."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'additive'


def build_base(X):
    continuous = [c for c in X.select_dtypes(include='number') if X[c].nunique() > 10]
    discrete = [c for c in X if c not in continuous]
    prep = ColumnTransformer([
        ('splines', SplineTransformer(n_knots=9, degree=3, knots='uniform', sparse_output=True), continuous),
        ('categories', OneHotEncoder(handle_unknown='ignore'), discrete),
    ], sparse_threshold=1.0)
    return make_pipeline(prep, LogisticRegression(C=2, solver='lbfgs', max_iter=500))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv')
    te = pd.read_csv(ROOT / 'test.csv')
    X = tr.drop(columns=['id', 'attrition'])
    T = te[X.columns]
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    base = build_base(a)
    base.fit(a, ya)
    la = base.decision_function(a)
    lb = base.decision_function(b)
    base_auc = roc_auc_score(yb, lb)
    print(f'Spline logistic AUC: {base_auc:.6f}', flush=True)
    params = dict(objective='binary', metric='auc', learning_rate=.035, num_leaves=7,
                  min_data_in_leaf=150, feature_fraction=.9, bagging_fraction=.9,
                  bagging_freq=1, lambda_l2=3, num_threads=10, verbosity=-1, seed=42)
    # LightGBM returns tree contributions; add the base log odds at inference.
    ca, cb = a.copy(), b.copy()
    cats = [c for c in X.select_dtypes(include=['object', 'str', 'bool']).columns]
    for c in cats:
        ca[c] = ca[c].astype('category')
        cb[c] = pd.Categorical(cb[c], categories=ca[c].cat.categories)
    ds = lgb.Dataset(ca, label=ya, init_score=la)
    vs = lgb.Dataset(cb, label=yb, init_score=lb, reference=ds)
    trees = lgb.train(params, ds, num_boost_round=1800, valid_sets=[vs],
                      callbacks=[lgb.early_stopping(120), lgb.log_evaluation(100)])
    p = expit(lb + trees.predict(cb, raw_score=True))
    auc = roc_auc_score(yb, p)
    print(f'Additive + trees AUC: {auc:.6f}', flush=True)
    pd.DataFrame({'id': tr.loc[b.index, 'id'], 'target': yb, 'prediction': p}).to_csv(OUT / 'validation.csv', index=False)
    metrics = dict(spline_auc=base_auc, corrected_auc=auc, best_iteration=trees.best_iteration)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    # Refit on all training data for submission.
    base = build_base(X)
    base.fit(X, y)
    lx, lt = base.decision_function(X), base.decision_function(T)
    cx, ct = X.copy(), T.copy()
    for c in cats:
        cx[c] = cx[c].astype('category')
        ct[c] = pd.Categorical(ct[c], categories=cx[c].cat.categories)
    final = lgb.train(params, lgb.Dataset(cx, label=y, init_score=lx),
                      num_boost_round=trees.best_iteration)
    pred = expit(lt + final.predict(ct, raw_score=True))
    pd.DataFrame({'id': te.id, 'attrition': pred}).to_csv(OUT / 'submission.csv', index=False)
    print(f'Saved {OUT / "submission.csv"}', flush=True)


if __name__ == '__main__':
    main()
