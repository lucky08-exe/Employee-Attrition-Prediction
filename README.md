# Predicting Employee Attrition

An implementation plan for [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12). The goal is to predict the probability that an employee leaves the company (`attrition = Yes`). Kaggle scores submissions using ROC AUC.

**Status:** Planning. The code and results described below are planned; no model has been trained in this repository.

## Data

The provided `train.csv` has 699,689 rows and 28 columns, including `id` and `attrition`. Features cover job level, pay, tenure, workload, employee scores and job categories.

Download `test.csv` and `sample_submission.csv` from the competition's Data tab. Place the files in `data/`:

```text
data/
  train.csv
  test.csv
  sample_submission.csv
```

Keep competition data and generated predictions out of Git. Join the competition and accept its rules before submitting.

## Planned repository layout

```text
README.md
requirements.txt
.gitignore
attrition/
  __init__.py
  features.py       # Shared feature creation for train and test
  train.py          # Cross-validation, training and submission generation
data/               # Local competition CSVs (ignored by Git)
artifacts/          # Models, scores and predictions (ignored by Git)
```

## Implementation steps

### 1. Inspect the data

- Check target balance, missing values, duplicates and feature distributions.
- Compare train and test distributions when the test file is available.
- Check whether `id` carries stable information; exclude it from the baseline.
- Map `No` to `0` and `Yes` to `1`.

### 2. Build the LightGBM baseline

- Use a shuffled, stratified 5-fold split with a fixed seed of 42.
- Preserve categorical columns as categories and use the same feature preparation for train and test.
- Train one model per fold with early stopping on validation AUC.
- Save out-of-fold (OOF) predictions, fold scores and each fold's best iteration.
- Average the five models' predictions for the test set.

### 3. Add features and measure their impact

Start with a small set of features:

| Feature | Calculation |
| --- | --- |
| Income per level | `monthly_income / job_level` |
| Tenure share | `years_at_company / total_working_years` |
| Promotion share | `years_since_promotion / years_at_company` |
| Prior work years | `total_working_years - years_at_company` |
| Burnout and engagement gap | `burnout_score - engagement_score` |
| Work pressure | `overtime_hours_per_week * burnout_score` |

Handle zero denominators as missing values. Compare each feature set using the same folds and retain changes that improve OOF AUC consistently.

### 4. Compare and blend models

- Try CatBoost and XGBoost after the LightGBM baseline is established.
- Tune learning rate, tree complexity and regularization using the same folds.
- Compare probability and rank averaging on OOF predictions.
- If adding target encoding, compute it inside training folds to prevent leakage.
- Track experiments and avoid choosing settings solely from the public leaderboard.

### 5. Prepare the submission

- Match predictions to the IDs and order in `sample_submission.csv`.
- Check for missing or duplicate IDs and nonfinite values.
- Export `submission.csv` with `id,attrition` and probabilities between 0 and 1.
- Upload the file to Kaggle manually and record the score with the experiment settings.

## Planned quick start

Once the training entry point and dependencies are implemented, the intended Windows workflow is:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m attrition.train --train data/train.csv --test data/test.csv --sample data/sample_submission.csv --output artifacts/lgbm
```

The planned training command will also accept just `--train data/train.csv` for a validation run before the test data is available.

## Expected outputs

```text
artifacts/lgbm/
  metrics.json               # Fold AUC, OOF AUC and training settings
  oof.csv                    # ID, target, fold and prediction
  feature_importance.csv     # Feature importance across folds
  fold_1.txt                 # One LightGBM model per fold
  ...
  submission.csv             # Created when test data is provided
```

## Milestones

- [ ] Data exploration and repository setup
- [ ] LightGBM baseline and reproducible validation
- [ ] Feature experiments
- [ ] Additional models and blending
- [ ] Final submission and experiment summary

Competition deadline: December 31, 2026, 23:59 UTC. Check the competition page for schedule changes.
