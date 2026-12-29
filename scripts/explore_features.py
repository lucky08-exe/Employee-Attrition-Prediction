"""Explore each training feature's relationship with employee attrition."""

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]


def main():
    train = pd.read_csv(PROJECT_DIR / "train.csv")
    target = train["attrition"].map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Unexpected or missing attrition labels")

    overall = target.mean()
    lines = [
        "# Feature exploration",
        "",
        f"Rows: {len(train):,}",
        f"Overall attrition rate: {overall:.2%}",
        "",
        "Rates describe associations in training data. They do not measure model importance.",
        "",
    ]
    summary = []

    for col in train.columns.drop(["id", "attrition"]):
        values = train[col]
        numeric = pd.api.types.is_numeric_dtype(
            values
        ) and not pd.api.types.is_bool_dtype(values)
        if numeric and values.nunique() > 10:
            groups = pd.qcut(values, q=10, duplicates="drop")
        else:
            groups = values
        table = target.groupby(groups, observed=True, dropna=False).agg(
            ["size", "mean"]
        )
        table = table.rename(columns={"size": "rows", "mean": "attrition_rate"})
        table["attrition_rate"] *= 100
        spread = table["attrition_rate"].max() - table["attrition_rate"].min()
        corr = values.corr(target) if numeric else None
        summary.append({"feature": col, "rate_spread_pp": spread, "pearson_r": corr})
        lines.extend(
            [
                f"## {col}",
                "",
                "Attrition rate is a percentage within each group.",
                "",
                "```text",
                table.round(2).to_string(),
                "```",
                "",
            ]
        )

    ranked = pd.DataFrame(summary).sort_values("rate_spread_pp", ascending=False)
    lines[6:6] = [
        "## Summary",
        "",
        "Rate spread is the difference between the highest and lowest group rates in percentage points.",
        "Numeric features with more than 10 values use quantile bins; other features use their values.",
        "Group sizes and binning affect comparisons.",
        "",
        "```text",
        ranked.round(3).to_string(index=False),
        "```",
        "",
    ]
    output = PROJECT_DIR / "artifacts" / "feature_exploration.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(ranked.round(3).to_string(index=False))
    print(f"Report saved to {output}")


if __name__ == "__main__":
    main()
