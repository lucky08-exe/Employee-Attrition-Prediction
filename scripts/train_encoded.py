"""Explore cross-fitted target statistics and binned feature interactions."""
import itertools
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'encoded'
TOP = ['engagement_score', 'burnout_score', 'manager_support_score',
       'work_life_balance_score', 'overtime_hours_per_week', 'salary_hike_pct']


def encode(a, b, y):
    """Fit statistics on a; produce out-of-fold encodings for a and mappings for b."""
    y = np.asarray(y, dtype=float)
    folds = np.empty(len(a), dtype=np.int8)
    for fold, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=73).split(a, y)):
        folds[valid] = fold
    left, right = {}, {}
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]) or pd.api.types.is_bool_dtype(a[c]):
            left[c], right[c] = a[c].to_numpy(dtype='float32'), b[c].to_numpy(dtype='float32')
        else:
            codes, _ = pd.factorize(pd.concat([a[c], b[c]], ignore_index=True))
            left[c], right[c] = codes[:len(a)].astype('float32'), codes[len(a):].astype('float32')

    def add_stat(name, ac, bc, smoothing):
        codes, _ = pd.factorize(np.concatenate([ac, bc]))
        ai, bi = codes[:len(a)], codes[len(a):]
        n = int(codes.max()) + 1
        count = np.bincount(ai, minlength=n)
        total = np.bincount(ai, weights=y, minlength=n)
        enc = np.empty(len(a), dtype='float32')
        for f in range(5):
            mask = folds == f
            fc = np.bincount(ai[mask], minlength=n)
            ft = np.bincount(ai[mask], weights=y[mask], minlength=n)
            prior = y[~mask].mean()
            enc[mask] = (total[ai[mask]] - ft[ai[mask]] + smoothing * prior) / (count[ai[mask]] - fc[ai[mask]] + smoothing)
        left[name] = enc
        right[name] = ((total[bi] + smoothing * y.mean()) / (count[bi] + smoothing)).astype('float32')

    for c in a:
        # Factorize together so unseen values get the same code in both arrays.
        codes, _ = pd.factorize(pd.concat([a[c], b[c]], ignore_index=True))
        add_stat('te_' + c, codes[:len(a)], codes[len(a):], 30)
    bins = {}
    for c in TOP:
        edges = np.unique(np.quantile(a[c], np.arange(1, 10) / 10))
        bins[c] = (np.searchsorted(edges, a[c]), np.searchsorted(edges, b[c]))
    for c, d in itertools.combinations(TOP, 2):
        ac, bc = bins[c]; ad, bd = bins[d]
        add_stat('pair_' + c + '_' + d, ac * 16 + ad, bc * 16 + bd, 50)
    return pd.DataFrame(left), pd.DataFrame(right)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv'); te = pd.read_csv(ROOT / 'test.csv')
    X = tr.drop(columns=['id', 'attrition']); T = te[X.columns]
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    print('Encoding holdout...', flush=True)
    aa, bb = encode(a, b, ya)
    params = dict(objective='binary', metric='auc', learning_rate=.035, num_leaves=15,
                  min_data_in_leaf=100, feature_fraction=.8, bagging_fraction=.85,
                  bagging_freq=1, lambda_l2=3, num_threads=10, verbosity=-1, seed=42)
    ds = lgb.Dataset(aa, label=ya.to_numpy()); vs = lgb.Dataset(bb, label=yb.to_numpy(), reference=ds)
    model = lgb.train(params, ds, num_boost_round=2200, valid_sets=[vs],
                      callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)])
    p = model.predict(bb)
    auc = roc_auc_score(yb, p)
    print(f'Encoded AUC: {auc:.6f}', flush=True)
    pd.DataFrame({'id': tr.loc[b.index, 'id'], 'target': yb, 'prediction': p}).to_csv(OUT / 'validation.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(dict(auc=auc, best_iteration=model.best_iteration), indent=2))
    if auc <= 0.836364:
        print('Below current XGBoost holdout; skipping full refit.', flush=True)
        return
    best = model.best_iteration
    del aa, bb, ds, vs, model
    print('Encoding full training set...', flush=True)
    aa, bb = encode(X, T, y)
    final = lgb.train(params, lgb.Dataset(aa, label=y.to_numpy()), num_boost_round=best)
    pred = final.predict(bb)
    pd.DataFrame({'id': te.id, 'attrition': pred}).to_csv(OUT / 'submission.csv', index=False)
    print('Submission saved.', flush=True)


if __name__ == '__main__':
    main()
