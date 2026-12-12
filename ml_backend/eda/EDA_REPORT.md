# Exploratory Data Analysis (EDA) Report

## 1. Project Information

Project: Enhanced Customer Churn Prediction Using Deep Learning and Explainable AI

Dataset: IBM Telco Customer Churn

## 2. Dataset Overview

- Total records: 7,043
- Total columns: 21
- Missing values: 0
- Duplicate rows: 0

## 3. Churn Distribution

| Customer Status | Count | Percentage |
|---|---:|---:|
| No Churn | 5,174 | 73.46% |
| Churn | 1,869 | 26.54% |

The target distribution is imbalanced. Therefore, model evaluation should consider precision, recall, F1-score and ROC-AUC along with accuracy.

## 4. Monthly Charges Analysis

| Statistic | Value |
|---|---:|
| Count | 7,043 |
| Mean | 64.76 |
| Standard Deviation | 30.09 |
| Minimum | 18.25 |
| Median | 70.35 |
| 75th Percentile | 89.85 |
| Maximum | 118.75 |

## 5. Visualizations

1. Customer Churn Distribution
2. Contract Type vs Customer Churn
3. Monthly Charges vs Customer Churn
4. Numeric Feature Correlation Heatmap

Chart location: `output/charts/`

## 6. Generated Files

- `output/summary.json`
- `output/column_summary.csv`
- `output/churn_distribution.csv`
- `output/charts/churn_distribution.png`
- `output/charts/contract_vs_churn.png`
- `output/charts/monthly_charges_vs_churn.png`
- `output/charts/correlation_heatmap.png`

## 7. Conclusion

The EDA process examined the dataset structure, missing values, duplicate records, target distribution and numerical statistics. Four visualizations were generated to support further analysis.

These findings provide a foundation for customer churn prediction and explainable AI.

Note: These are dataset analysis results, not model performance results.
