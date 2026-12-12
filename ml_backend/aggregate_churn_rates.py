"""Rebuild aggregate churn-by-segment chart data from the bundled IBM CSV."""
import json
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
CSV = BASE / "data" / "exl.csv"
OUTPUT = BASE.parent / "public" / "churn-breakdown.json"
EXPECTED_ROWS = 7043


def summarize(df, column, order, display, title, color):
    groups = []
    for value in order:
        subset = df.loc[df[column].eq(value), "Churn"]
        customers = int(subset.size)
        churned = int(subset.eq("Yes").sum())
        groups.append({
            "label": value,
            "display": display[value],
            "customers": customers,
            "churned": churned,
            "rate": (churned / customers) if customers else 0.0,
        })
    assert sum(g["customers"] for g in groups) == len(df), column
    assert sum(g["churned"] for g in groups) == int(df["Churn"].eq("Yes").sum()), column
    return {"id": column, "title": title, "color": color, "groups": groups}


def main():
    df = pd.read_csv(CSV)
    if df.shape != (EXPECTED_ROWS, 21):
        raise ValueError(f"Expected original IBM CSV shape {(EXPECTED_ROWS, 21)}, got {df.shape}")
    if df["customerID"].nunique() != EXPECTED_ROWS or df["customerID"].duplicated().any():
        raise ValueError("customerID must be unique; refusing to aggregate changed data")
    if set(df["Churn"].dropna().unique()) != {"Yes", "No"}:
        raise ValueError("Unexpected target values")
    df["Tenure group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                                labels=["0–12 months", "13–24 months", "25–48 months", "49–72 months"],
                                right=True, include_lowest=True)
    charts = [
        summarize(df, "Contract", ["Month-to-month", "One year", "Two year"],
                  {"Month-to-month": "Month-to-\nmonth", "One year": "One year", "Two year": "Two year"},
                  "Churn by Contract Type", "#fa5a67"),
        summarize(df, "PaymentMethod", ["Electronic check", "Credit card (automatic)", "Bank transfer (automatic)", "Mailed check"],
                  {"Electronic check": "Electronic\ncheck", "Credit card (automatic)": "Credit\ncard", "Bank transfer (automatic)": "Bank\ntransfer", "Mailed check": "Mailed\ncheck"},
                  "Churn by Payment Method", "#ffa64d"),
        summarize(df, "InternetService", ["DSL", "Fiber optic", "No"],
                  {"DSL": "DSL", "Fiber optic": "Fiber optic", "No": "No internet"},
                  "Churn by Internet Service", "#5868ee"),
        summarize(df, "Tenure group", ["0–12 months", "13–24 months", "25–48 months", "49–72 months"],
                  {"0–12 months": "0–12", "13–24 months": "13–24", "25–48 months": "25–48", "49–72 months": "49–72"},
                  "Churn by Tenure Group", "#40c95a"),
    ]
    total_churned = int(df["Churn"].eq("Yes").sum())
    # Independent row-level check of the chart's headline counts.
    assert sum(charts[0]["groups"][i]["customers"] for i in range(3)) == EXPECTED_ROWS
    assert sum(charts[0]["groups"][i]["churned"] for i in range(3)) == total_churned
    payload = {
        "source": "ml_backend/data/exl.csv",
        "dataset": "IBM Telco Customer Churn",
        "customers": EXPECTED_ROWS,
        "churned_customers": total_churned,
        "measure": "Within-group churn rate = customers with Churn=Yes / all customers in that group",
        "tenure_bins": "0–12, 13–24, 25–48, 49–72 months; non-overlapping inclusive ranges by upper bound",
        "interpretation": "Descriptive dataset segment rates; not SHAP feature attributions and not causal effects.",
        "charts": charts,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": EXPECTED_ROWS, "churned": total_churned,
                      "charts": [{"title": c["title"], "rates_pct": [round(g["rate"]*100, 2) for g in c["groups"]],
                                  "customers": [g["customers"] for g in c["groups"]]} for c in charts],
                      "output": str(OUTPUT)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
