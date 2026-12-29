"""Run the project workflow from the repository root."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    'explore': ['explore_features.py'],
    'logistic': ['train_logistic.py', 'predict_logistic.py'],
    'ensemble': ['train_lightgbm.py', 'train_xgboost.py', 'train_features.py', 'train_risk_scores.py'],
    'residuals': ['analyze_residuals.py'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=STEPS, help='Workflow to run')
    args = parser.parse_args()
    required = ['train.csv'] if args.workflow == 'explore' else ['train.csv', 'test.csv']
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        parser.error(f"Missing {', '.join(missing)} in {ROOT}; download the Kaggle data first.")
    for script in STEPS[args.workflow]:
        subprocess.run([sys.executable, str(ROOT / 'scripts' / script)], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
