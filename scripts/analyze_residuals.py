"""Find patterns left in the existing blend's held-out errors."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    train = pd.read_csv(ROOT / 'train.csv').set_index('id')
    art = ROOT / 'artifacts'
    x = pd.read_csv(art / 'xgboost/validation.csv').set_index('id')
    l = pd.read_csv(art / 'lightgbm/validation.csv').set_index('id').loc[x.index]
    data = train.loc[x.index].drop(columns='attrition')
    residual = x.target.to_numpy() - (0.8*x.prediction.to_numpy() + 0.2*l.prediction.to_numpy())
    groups = {}
    for c in data:
        if pd.api.types.is_numeric_dtype(data[c]) and data[c].nunique() > 12:
            groups[c] = pd.qcut(data[c], 8, labels=False, duplicates='drop').to_numpy()
        else:
            groups[c] = pd.factorize(data[c])[0]
    rows = []
    for c, d in itertools.combinations(groups, 2):
        a, b = groups[c], groups[d]
        na, nb = int(a.max())+1, int(b.max())+1
        k = a*nb+b
        n = np.bincount(k, minlength=na*nb).reshape(na, nb)
        s = np.bincount(k, weights=residual, minlength=na*nb).reshape(na, nb)
        mean = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
        ma = s.sum(axis=1) / np.maximum(n.sum(axis=1), 1)
        mb = s.sum(axis=0) / np.maximum(n.sum(axis=0), 1)
        interaction = mean - ma[:, None] - mb[None, :] + residual.mean()
        rms = np.sqrt(np.sum(n * interaction**2) / n.sum())
        rows.append((c, d, rms))
    result = pd.DataFrame(rows, columns=['feature_a', 'feature_b', 'residual_interaction_rms'])
    result = result.sort_values('residual_interaction_rms', ascending=False)
    result.to_csv(art / 'residual_interactions.csv', index=False)
    print(result.head(20).to_string(index=False))


if __name__ == '__main__':
    main()
