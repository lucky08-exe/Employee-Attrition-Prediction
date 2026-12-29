"""Evaluate engineered features against the existing XGBoost/LightGBM blend."""
import itertools
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'features'


def features(raw):
    x = raw.copy()
    e, b, m, w, o = (x[c] for c in ['engagement_score', 'burnout_score',
        'manager_support_score', 'work_life_balance_score', 'overtime_hours_per_week'])
    x['engagement_burnout_gap'] = e - b
    x['support_burnout_gap'] = m - b
    x['balance_burnout_gap'] = w - b
    x['wellbeing_mean'] = (e + m + w - b) / 4
    x['overtime_burnout'] = o * b
    x['overtime_balance'] = o / (w + 1)
    x['promotion_tenure_share'] = x.years_since_promotion / (x.years_at_company + 1)
    x['tenure_career_share'] = x.years_at_company / (x.total_working_years + 1)
    x['prior_career_years'] = x.total_working_years - x.years_at_company
    x['income_per_level'] = x.monthly_income / x.job_level
    x['income_per_career_year'] = x.monthly_income / (x.total_working_years + 1)
    x['review_performance_gap'] = x.last_review_score - x.performance_rating
    top = ['engagement_score', 'burnout_score', 'manager_support_score', 'work_life_balance_score']
    for c, d in itertools.combinations(top, 2):
        x[c + '_times_' + d] = x[c] * x[d]
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv'); te = pd.read_csv(ROOT / 'test.csv')
    X = features(tr.drop(columns=['id', 'attrition'])); T = features(te.drop(columns='id'))
    for c in X.select_dtypes(include=['object', 'str', 'bool']).columns:
        X[c] = X[c].astype('category')
        T[c] = pd.Categorical(T[c], categories=X[c].cat.categories)
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    params = dict(objective='binary', metric='auc', learning_rate=.035, num_leaves=15,
                  min_data_in_leaf=100, feature_fraction=.85, bagging_fraction=.85,
                  bagging_freq=1, lambda_l2=3, num_threads=10, verbosity=-1, seed=42)
    ds = lgb.Dataset(a, label=ya); vs = lgb.Dataset(b, label=yb, reference=ds)
    model = lgb.train(params, ds, num_boost_round=1800, valid_sets=[vs],
                      callbacks=[lgb.early_stopping(120), lgb.log_evaluation(100)])
    p = model.predict(b); auc = roc_auc_score(yb, p)
    ids = tr.loc[b.index, 'id'].to_numpy()
    def valid(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'validation.csv').set_index('id').loc[ids, 'prediction'].to_numpy()
    old = .8*valid('xgboost') + .2*valid('lightgbm')
    scores = [(float(v), float(roc_auc_score(yb, v*p+(1-v)*old))) for v in np.linspace(0, 1, 11)]
    weight, blend = max(scores, key=lambda v: v[1])
    importance = pd.DataFrame({'feature': model.feature_name(), 'gain': model.feature_importance('gain')}).sort_values('gain', ascending=False)
    importance.to_csv(OUT / 'importance.csv', index=False)
    pd.DataFrame({'id': ids, 'target': yb.to_numpy(), 'prediction': p}).to_csv(OUT / 'validation.csv', index=False)
    metrics = dict(feature_auc=auc, blend_auc=blend, feature_weight=weight, best_iteration=model.best_iteration, scores=scores)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    if weight == 0:
        print('No blend improvement; skipping full refit.', flush=True)
        return
    final = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=model.best_iteration)
    pred = final.predict(T)
    def sub(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'submission.csv').set_index('id').loc[te.id, 'attrition'].to_numpy()
    old_test = .8*sub('xgboost') + .2*sub('lightgbm')
    pd.DataFrame({'id': te.id, 'attrition': weight*pred + (1-weight)*old_test}).to_csv(OUT / 'blend_submission.csv', index=False)
    print('Feature blend saved.', flush=True)


if __name__ == '__main__':
    main()
