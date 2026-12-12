import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "exl.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a Churn column.")

    churn_counts = df["Churn"].value_counts(dropna=False)
    churn_percentages = (
        df["Churn"].value_counts(normalize=True, dropna=False) * 100
    )

    numeric_df = df.select_dtypes(include="number")

    summary = {
        "dataset": "IBM Telco Customer Churn",
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "missing_values_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values_by_column": {
            str(k): int(v) for k, v in df.isnull().sum().items()
        },
        "churn_distribution": {
            str(k): {
                "count": int(churn_counts[k]),
                "percentage": round(float(churn_percentages[k]), 2)
            }
            for k in churn_counts.index
        },
        "numeric_summary": numeric_df.describe().to_dict()
    }

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, default=str)

    df.describe(include="all").transpose().to_csv(
        OUTPUT_DIR / "column_summary.csv"
    )

    churn_counts.rename_axis("Churn").reset_index(
        name="Customer_Count"
    ).to_csv(OUTPUT_DIR / "churn_distribution.csv", index=False)

    print("\nEDA ANALYSIS COMPLETED")
    print("----------------------")
    print("Dataset shape:", df.shape)
    print("Missing values:", summary["missing_values_total"])
    print("Duplicate rows:", summary["duplicate_rows"])
    print("\nChurn distribution:")
    print(pd.DataFrame({
        "Count": churn_counts,
        "Percentage": churn_percentages.round(2)
    }))
    print("\nOutput folder:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
