"""Evaluate CatBoost and a three model probability blend."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from train_features import features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'catboost'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv'); te = pd.read_csv(ROOT / 'test.csv')
    X = features(tr.drop(columns=['id', 'attrition'])); T = features(te.drop(columns='id'))
    cats = X.select_dtypes(include=['object', 'str', 'bool']).columns.tolist()
    for c in cats:
        X[c] = X[c].astype(str); T[c] = T[c].astype(str)
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    params = dict(loss_function='Logloss', eval_metric='AUC', depth=4,
                  learning_rate=.06, l2_leaf_reg=5, thread_count=10, one_hot_max_size=32,
                  random_seed=42, allow_writing_files=False, cat_features=cats)
    model = CatBoostClassifier(iterations=1000, **params)
    model.fit(a, ya, eval_set=(b, yb), early_stopping_rounds=100, verbose=100)
    p = model.predict_proba(b)[:, 1]
    best = model.get_best_iteration() + 1
    ids = tr.loc[b.index, 'id'].to_numpy()
    def valid(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'validation.csv').set_index('id').loc[ids, 'prediction'].to_numpy()
    previous = .8*(.8*valid('xgboost') + .2*valid('lightgbm')) + .2*valid('features')
    scores = [(roc_auc_score(yb, w*p + (1-w)*previous), float(w)) for w in np.linspace(0, 1, 11)]
    score, cw = max(scores)
    auc = roc_auc_score(yb, p)
    pd.DataFrame({'id': ids, 'target': yb.to_numpy(), 'prediction': p}).to_csv(OUT / 'validation.csv', index=False)
    metrics = dict(catboost_auc=auc, blend_auc=score, catboost_weight=cw, best_iterations=best)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    if cw == 0:
        print('CatBoost adds no holdout gain; skipping full refit.', flush=True)
        return
    final = CatBoostClassifier(iterations=best, **params)
    final.fit(X, y, verbose=False)
    final.save_model(str(OUT / 'model.cbm'))
    cp = final.predict_proba(T)[:, 1]
    def sub(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'submission.csv').set_index('id').loc[te.id, 'attrition'].to_numpy()
    previous_test = pd.read_csv(ROOT / 'artifacts/features/blend_submission.csv').set_index('id').loc[te.id, 'attrition'].to_numpy()
    pd.DataFrame({'id': te.id, 'attrition': cw*cp + (1-cw)*previous_test}).to_csv(OUT / 'blend_submission.csv', index=False)
    print('Blend submission saved.', flush=True)


if __name__ == '__main__':
    main()
