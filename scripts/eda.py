from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

train = pd.read_csv(PROJECT_DIR / "train.csv")
target = train["attrition"].map({"No": 0, "Yes": 1})
