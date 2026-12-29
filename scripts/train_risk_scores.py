"""Test cross-fitted linear risk scores as inputs to boosted trees."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_features import features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'risk_scores'
GROUPS = [
    ['engagement_score', 'burnout_score', 'manager_support_score', 'work_life_balance_score'],
    ['overtime_hours_per_week', 'commute_minutes', 'business_travel_days_per_year', 'work_mode'],
    ['monthly_income', 'job_level', 'salary_hike_pct', 'stock_option_level'],
    ['years_at_company', 'total_working_years', 'years_since_promotion', 'age', 'num_prior_companies'],
    ['performance_rating', 'last_review_score', 'training_hours', 'perceived_ai_job_risk'],
]


def risk_model(x):
    nums = x.select_dtypes(include='number').columns.tolist()
    cats = [c for c in x if c not in nums]
    prep = ColumnTransformer([('num', StandardScaler(), nums),
                              ('cat', OneHotEncoder(handle_unknown='ignore'), cats)])
    return make_pipeline(prep, LogisticRegression(max_iter=150))


def add_scores(a, b, y):
    aa, bb = features(a), features(b)
    groups = [list(a.columns)] + GROUPS
    folds = list(StratifiedKFold(5, shuffle=True, random_state=73).split(a, y))
    for i, cols in enumerate(groups):
        oof = np.empty(len(a))
        for train, valid in folds:
            model = risk_model(a.iloc[train][cols]).fit(a.iloc[train][cols], y.iloc[train])
            oof[valid] = model.decision_function(a.iloc[valid][cols])
        model = risk_model(a[cols]).fit(a[cols], y)
        aa[f'risk_{i}'] = oof
        bb[f'risk_{i}'] = model.decision_function(b[cols])
    for c in aa.select_dtypes(include=['object', 'str', 'bool']).columns:
        aa[c] = aa[c].astype('category')
        bb[c] = pd.Categorical(bb[c], categories=aa[c].cat.categories)
    return aa, bb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / 'train.csv'); te = pd.read_csv(ROOT / 'test.csv')
    X = tr.drop(columns=['id', 'attrition']); T = te[X.columns]
    y = tr.attrition.map({'No': 0, 'Yes': 1})
    a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    print('Cross-fitting risk scores...', flush=True)
    aa, bb = add_scores(a, b, ya)
    params = dict(objective='binary', metric='auc', learning_rate=.035, num_leaves=15,
                  min_data_in_leaf=100, feature_fraction=.85, bagging_fraction=.85,
                  bagging_freq=1, lambda_l2=3, num_threads=10, verbosity=-1, seed=42)
    ds = lgb.Dataset(aa, label=ya); vs = lgb.Dataset(bb, label=yb, reference=ds)
    model = lgb.train(params, ds, num_boost_round=1800, valid_sets=[vs],
                      callbacks=[lgb.early_stopping(120), lgb.log_evaluation(100)])
    p = model.predict(bb); auc = roc_auc_score(yb, p)
    ids = tr.loc[b.index, 'id'].to_numpy()
    def valid(name):
        return pd.read_csv(ROOT / 'artifacts' / name / 'validation.csv').set_index('id').loc[ids, 'prediction'].to_numpy()
    old = .8*valid('xgboost') + .2*valid('lightgbm')
    fp = valid('features')
    scores = [(float(w), float(roc_auc_score(yb, w*p+(1-w)*(.8*old+.2*fp)))) for w in np.linspace(0, 1, 11)]
    weight, blend = max(scores, key=lambda t: t[1])
    metrics = dict(risk_auc=auc, blend_auc=blend, risk_weight=weight, best_iteration=model.best_iteration)
    print(json.dumps(metrics, indent=2), flush=True)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    pd.DataFrame({'id': ids, 'target': yb.to_numpy(), 'prediction': p}).to_csv(OUT / 'validation.csv', index=False)
    pd.DataFrame({'feature': model.feature_name(), 'gain': model.feature_importance('gain')}).sort_values('gain', ascending=False).to_csv(OUT / 'importance.csv', index=False)
    if weight == 0:
        return
    best = model.best_iteration
    del aa, bb, ds, vs, model
    print('Refitting on all data...', flush=True)
    aa, bb = add_scores(X, T, y)
    final = lgb.train(params, lgb.Dataset(aa, label=y), num_boost_round=best)
    p = final.predict(bb)
    def sub(name, filename='submission.csv'):
        return pd.read_csv(ROOT / 'artifacts' / name / filename).set_index('id').loc[te.id, 'attrition'].to_numpy()
    # features/blend_submission already includes 80% of the old blend.
    previous = sub('features', 'blend_submission.csv')
    pd.DataFrame({'id': te.id, 'attrition': weight*p+(1-weight)*previous}).to_csv(OUT / 'blend_submission.csv', index=False)
    print('Saved risk score blend.', flush=True)


if __name__ == '__main__':
    main()
