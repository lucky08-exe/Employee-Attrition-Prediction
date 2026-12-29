
# Employee Attrition Prediction

**Predicting employee attrition with machine learning.**

> A tabular classification project for [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12), exploring employee attrition prediction through exploratory data analysis, gradient boosting, feature engineering, and ensemble modelling.

<p align="center">
  <img src="https://img.shields.io/badge/language-Python-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/models-XGBoost%20%7C%20LightGBM-green.svg" alt="Models">
  <img src="https://img.shields.io/badge/evaluation-ROC%20AUC-purple.svg" alt="ROC AUC">
  <img src="https://img.shields.io/badge/status-completed-blue.svg" alt="Status">
  <img src="https://img.shields.io/badge/development-AI%20assisted-lightgrey.svg" alt="AI Assisted">
</p>

---

## Results

| Model | Local ROC AUC |
|---|---:|
| Logistic Regression | 0.831362 |
| LightGBM | 0.835868 |
| XGBoost | 0.836364 |
| XGBoost + LightGBM | 0.836383 |
| Engineered Feature Blend | 0.836456 |
| **Risk Score Blend** | **0.836508** |

The final approach combines boosted-tree models, engineered features, and learned risk scores to achieve the best local ROC AUC.

> **Validation note:** All results are based on a stratified 80/20 holdout split. The same holdout was used for early stopping and blend selection, so small improvements should be treated cautiously. Kaggle leaderboard scores may differ.

---

## Overview

Employee attrition is a classification problem in which the objective is to estimate the likelihood of an employee leaving an organization based on available employee-related features.

This project explores the problem through a progression of machine learning approaches, starting with a simple baseline and gradually introducing more complex models, feature engineering, and prediction blending.

The goal is not just to train a single model, but to evaluate different approaches and combine complementary predictive signals to improve performance.

## Dataset

The project uses the [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) dataset.

| Property | Value |
|---|---:|
| Training Records | 699,689 |
| Test Records | 299,867 |
| Target | `attrition` |
| Positive Class | `Yes` |
| Negative Class | `No` |
| Positive Class Rate | ~17.79% |
| Evaluation Metric | ROC AUC |

The training dataset contains the target column, while the test dataset is used to generate predictions for submission.

## Approach

The modelling workflow follows an incremental approach, evaluating progressively more complex methods.

### 1. Exploratory Data Analysis

The initial exploration focuses on understanding the dataset and identifying potentially useful predictive patterns.

- Missing values and duplicate records
- Feature distributions
- Target class balance
- Attrition rates across employee groups
- Relationships between numerical features and attrition

Engagement and burnout showed some of the strongest numerical correlations with the target.

The exploration workflow generates a feature report to support subsequent modelling decisions.

### 2. Data Preprocessing

The data is prepared for modelling through a consistent preprocessing pipeline.

- Exclude `id` from model inputs
- Encode `No` as `0` and `Yes` as `1`
- Use stratified sampling to preserve target distribution during validation
- Prepare features according to individual model requirements

### 3. Logistic Regression Baseline

Logistic Regression provides a simple baseline for evaluating the predictive signal available in the dataset.

It establishes a reference point before introducing more complex models and helps measure the improvements achieved through nonlinear modelling and feature engineering.

**Local ROC AUC: 0.831362**

### 4. Gradient Boosting Models

LightGBM and XGBoost are introduced to capture nonlinear relationships and feature interactions that a linear model may not represent effectively.

Both models are evaluated independently before their predictions are combined.

| Model | Local ROC AUC |
|---|---:|
| LightGBM | 0.835868 |
| XGBoost | 0.836364 |

### 5. Feature Engineering

Additional features are constructed to represent relationships and patterns that may not be directly captured by the original columns.

These features are incorporated into the modelling workflow and evaluated alongside the existing boosted-tree models.

The engineered feature blend achieves a local ROC AUC of **0.836456**.

### 6. Risk Score Blending

The final workflow incorporates learned risk scores alongside the existing model predictions.

The approach combines complementary predictive signals from:

- Gradient-boosted models
- Engineered features
- Learned risk scores

The resulting blend achieves the best local ROC AUC of **0.836508**.

## Implementation

The project is implemented in Python with a command-line workflow for data exploration, baseline modelling, and ensemble training.

| Component | Purpose |
|---|---|
| Exploration | Inspect dataset characteristics and generate feature reports |
| Logistic Regression | Establish a baseline and generate predictions |
| LightGBM | Train a gradient-boosted tree model |
| XGBoost | Train an alternative boosted-tree model |
| Feature Engineering | Construct additional predictive features |
| Risk Score Blending | Combine complementary predictive signals |
| Submission Pipeline | Generate predictions in Kaggle submission format |

The ensemble workflow executes its components in dependency order and generates the final submission file.

## Development

This project was developed with AI assistance for implementation, debugging, and experimentation.

The workflow involved iterative model development, evaluation, feature engineering, and experimentation with different prediction combinations.

## Setup & Run

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Kaggle competition dataset

### Installation

Clone the repository and install dependencies:

```powershell
uv sync --frozen
```

### Dataset Setup

Download the competition data from [Kaggle](https://www.kaggle.com/competitions/playground-series-s6e12) after accepting the competition rules.

Place the following files in the repository root:

```text
train.csv
test.csv
```

Competition data, generated predictions, and trained models are excluded from Git.

### Run Data Exploration

```powershell
uv run python main.py explore
```

Generates a feature report covering the dataset and target relationships.

### Train the Baseline

```powershell
uv run python main.py logistic
```

Trains Logistic Regression and generates test predictions.

### Run the Ensemble

```powershell
uv run python main.py ensemble
```

Runs LightGBM, XGBoost, engineered features, and cross-fitted risk scores in dependency order.

The complete workflow may take several minutes or longer on CPU.

### Submission

The final submission is generated at:

```text
artifacts/risk_scores/blend_submission.csv
```

The generated CSV can be submitted to the Kaggle competition for leaderboard evaluation.
