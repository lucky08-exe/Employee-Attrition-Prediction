"""Regularized logistic regression over binned features and feature crosses."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'interactions'
TOP = ['engagement_score', 'burnout_score', 'manager_support_score',
       'work_life_balance_score', 'overtime_hours_per_week', 'salary_hike_pct']


def design(a, b):
    ac, bc, sizes = {}, {}, {}
    nums = []
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
            nums.append(c)
            edges = np.unique(np.quantile(a[c], np.arange(1, 25) / 25))
            ac[c] = np.searchsorted(edges, a[c]).astype('int32')
            bc[c] = np.searchsorted(edges, b[c]).astype('int32')
            sizes[c] = len(edges) + 1
        else:
            cat = pd.Categorical(a[c])
            ac[c] = cat.codes.astype('int32') + 1
            bc[c] = pd.Categorical(b[c], categories=cat.categories).codes.astype('int32') + 1
            sizes[c] = len(cat.categories) + 1
    pairs = list(itertools.combinations(TOP, 2))
    pairs += [(c, d) for c in TOP for d in ['job_role', 'work_mode', 'job_level']]

    def matrix(codes, raw, scaler=None):
        cols, widths = [codes[c] for c in a], [sizes[c] for c in a]
        for c, d in pairs:
            cols.append(codes[c] * sizes[d] + codes[d])
            widths.append(sizes[c] * sizes[d])
        offsets = np.cumsum([0] + widths[:-1], dtype='int32')
        indices = (np.column_stack(cols) + offsets).astype('int32')
        n, k = indices.shape
        onehot = sparse.csr_matrix((np.ones(n*k, dtype='float32'), indices.ravel(),
                                    np.arange(0, (n+1)*k, k, dtype='int32')),
                                   shape=(n, sum(widths)))
        if scaler is None:
            scaler = StandardScaler().fit(raw[nums])
        numeric = sparse.csr_matrix(scaler.transform(raw[nums]).astype('float32'))
        return sparse.hstack([onehot, numeric], format='csr'), scaler

    aa, scaler = matrix(ac, a)
    bb, _ = matrix(bc, b, scaler)
    return aa, bb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv'); te = pd.read_csv(ROOT / 'test.csv')
    X = tr.drop(columns=['id', 'attrition']); T = te[X.columns]
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    print('Building interaction matrices...', flush=True)
    aa, bb = design(a, b)
    model = LogisticRegression(C=.1, max_iter=200, solver='lbfgs')
    model.fit(aa, ya)
    p = model.predict_proba(bb)[:, 1]
    auc = roc_auc_score(yb, p)
    ids = tr.loc[b.index, 'id'].to_numpy()
    def valid(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'validation.csv').set_index('id').loc[ids, 'prediction'].to_numpy()
    old = .8*valid('xgboost') + .2*valid('lightgbm')
    scores = [(float(w), float(roc_auc_score(yb, w*p+(1-w)*old))) for w in np.linspace(0, 1, 11)]
    weight, blend = max(scores, key=lambda item: item[1])
    metrics = dict(interaction_auc=auc, blend_auc=blend, interaction_weight=weight, scores=scores)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    if weight == 0:
        return
    del aa, bb, model
    aa, bb = design(X, T)
    model = LogisticRegression(C=.1, max_iter=200, solver='lbfgs').fit(aa, y)
    pred = model.predict_proba(bb)[:, 1]
    def sub(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'submission.csv').set_index('id').loc[te.id, 'attrition'].to_numpy()
    old_test = .8*sub('xgboost') + .2*sub('lightgbm')
    pd.DataFrame({'id': te.id, 'attrition': weight*pred+(1-weight)*old_test}).to_csv(OUT / 'blend_submission.csv', index=False)


if __name__ == '__main__':
    main()
