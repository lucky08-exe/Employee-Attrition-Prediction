# Experiment notes

## Data exploration

Training contains 699,689 rows and test contains 299,867 rows. The target is `attrition`; 17.79% of training rows are positive. No missing values were observed in either CSV. Feature exploration reports group rates and Pearson correlations, which describe associations rather than model importance.

## Modelling

The logistic baseline uses scaled numerical features and one hot encoded categories. The tree models use native categorical handling where supported. All comparisons use the same stratified holdout. The strongest tested blend combines XGBoost, LightGBM, engineered features and cross-fitted logistic risk scores.

| Additional experiment | Local ROC AUC |
|---|---:|
| Spline logistic + LightGBM correction | 0.836211 |
| Cross-fitted target encoding + LightGBM | 0.836350 |
| CatBoost with engineered features | 0.835536 |
| Neural network | 0.831445 |
| Binned interaction logistic regression | 0.826304 |

The engagement minus burnout gap and a combined wellbeing score had high split gain in the engineered LightGBM model. Split gain is model dependent; correlated features can share importance. Repeated holdout use and blend selection limit confidence in small improvements.
