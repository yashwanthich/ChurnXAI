import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "exl.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "charts"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    required = ["Churn", "Contract", "MonthlyCharges"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    sns.set_theme(style="whitegrid")

    # 1. Churn distribution
    counts = df["Churn"].value_counts()
    plt.figure(figsize=(7, 6))
    plt.pie(
        counts.values,
        labels=counts.index.astype(str),
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title("Customer Churn Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "churn_distribution.png", dpi=300)
    plt.close()

    # 2. Contract type vs churn
    contract_data = pd.crosstab(df["Contract"], df["Churn"])
    contract_data.plot(kind="bar", figsize=(9, 6))
    plt.title("Contract Type vs Customer Churn")
    plt.xlabel("Contract Type")
    plt.ylabel("Customer Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "contract_vs_churn.png", dpi=300)
    plt.close()

    # 3. Monthly charges vs churn
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges vs Customer Churn")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_charges_vs_churn.png", dpi=300)
    plt.close()

    # 4. Numeric correlation heatmap
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )
        plt.title("Numeric Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)
        plt.close()

    print("\nCHART GENERATION COMPLETED")
    print("--------------------------")
    print("Charts saved in:", OUTPUT_DIR)
    for file in sorted(OUTPUT_DIR.glob("*.png")):
        print(file.name)

if __name__ == "__main__":
    main()
