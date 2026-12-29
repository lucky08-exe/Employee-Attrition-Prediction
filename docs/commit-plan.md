# Suggested commits

Review the staged diff before each commit. Keep local CSVs, models and submissions out of Git.

1. `chore: configure Python project and ignore local artifacts`
   - `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock`
2. `feat: add data exploration and logistic baseline`
   - `scripts/eda.py`, `scripts/explore_features.py`, `scripts/train_logistic.py`, `scripts/predict_logistic.py`
3. `feat: add boosted tree and feature blend workflows`
   - `scripts/train_lightgbm.py`, `scripts/train_xgboost.py`, `scripts/train_features.py`, `scripts/train_risk_scores.py`, `scripts/analyze_residuals.py`
4. `experiment: record alternative modelling approaches`
   - Remaining scripts in `scripts/` for CatBoost, encoding, splines, interactions and neural networks
5. `docs: document setup, results and reproduction`
   - `main.py`, `README.md`, `docs/`, and any removal of obsolete root scripts

When staging the move from the old root layout, include the corresponding root file deletions if those files are tracked. Review `AGENTS.md` separately before including your local agent instructions.
