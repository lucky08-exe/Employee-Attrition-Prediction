"""Try a small neural network on standardized and engineered tabular features."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_features import features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'neural'


def preprocess(a, b):
    nums = a.select_dtypes(include='number').columns.tolist()
    cats = [c for c in a if c not in nums]
    prep = ColumnTransformer([('num', StandardScaler(), nums),
                              ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats)])
    return prep.fit_transform(a).astype('float32'), prep.transform(b).astype('float32')


def new_model():
    return MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=1024,
                         learning_rate_init=.001, alpha=.01, random_state=42)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv'); te = pd.read_csv(ROOT / 'test.csv')
    X = features(tr.drop(columns=['id', 'attrition'])); T = features(te.drop(columns='id'))
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    aa, bb = preprocess(a, b)
    model, best_model, best, best_epoch = new_model(), None, 0, 0
    for epoch in range(1, 41):
        model.partial_fit(aa, ya, classes=np.array([0, 1]))
        p = model.predict_proba(bb)[:, 1]
        score = roc_auc_score(yb, p)
        if score > best:
            best, best_epoch, best_model = score, epoch, copy.deepcopy(model)
        print(f'Epoch {epoch}: {score:.6f} (best {best:.6f})', flush=True)
        if epoch - best_epoch >= 6:
            break
    p = best_model.predict_proba(bb)[:, 1]
    ids = tr.loc[b.index, 'id'].to_numpy()
    def valid(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'validation.csv').set_index('id').loc[ids, 'prediction'].to_numpy()
    old = .8*(.8*valid('xgboost')+.2*valid('lightgbm')) + .2*valid('features')
    scores = [(float(w), float(roc_auc_score(yb, w*p+(1-w)*old))) for w in np.linspace(0, 1, 11)]
    weight, blend = max(scores, key=lambda v: v[1])
    metrics = dict(neural_auc=best, best_epoch=best_epoch, blend_auc=blend, neural_weight=weight)
    print(json.dumps(metrics, indent=2), flush=True)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    if weight == 0:
        return
    del aa, bb, model, best_model
    aa, tt = preprocess(X, T)
    model = new_model()
    for _ in range(best_epoch):
        model.partial_fit(aa, y, classes=np.array([0, 1]))
    pred = model.predict_proba(tt)[:, 1]
    old_test = pd.read_csv(ROOT / 'artifacts/features/blend_submission.csv').set_index('id').loc[te.id, 'attrition'].to_numpy()
    pd.DataFrame({'id': te.id, 'attrition': weight*pred+(1-weight)*old_test}).to_csv(OUT / 'blend_submission.csv', index=False)
    print('Neural blend saved.', flush=True)


if __name__ == '__main__':
    main()
