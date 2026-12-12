# XGBoost / CatBoost / DNN comparison

## Outcome

The experiment did **not** reach the requested 95.59% benchmark. The best development-CV candidate was selected before its final test evaluation. This is an honest best-candidate report, **not a successful 95.59% result**.

## Method

- Dataset: the bundled IBM Telco Customer Churn CSV, 7,043 rows; `customerID` excluded.
- Source cleaning: parse `TotalCharges`; 11 blank cells are at tenure=0 and are treated as zero accumulated charges.
- A predeclared 20% stratified holdout (1,409 customers; test seed 20261008) was reserved. All preprocessing, feature engineering choices, class-weight choices, CV, model selection and threshold selection used only the 5,634-customer development set.
- Compared 16 configurations across XGBoost, native-categorical CatBoost, and DNN, using five stratified development folds. Encoders/scalers were fitted within each training fold. Early stopping used a nested split of each fold's training portion, not the fold scoring rows.
- Threshold was chosen from development out-of-fold predictions, subject to recall not falling below the user-provided baseline recall of 63.64%; threshold = 0.41. No test threshold tuning.
- Only the CV-selected champion was evaluated on the final holdout. Its test metrics were not used to modify candidates.

## Selected candidate

CatBoost, depth 4, learning rate 0.03, L2 leaf regularization 5, unweighted, 340 iterations (median best iteration from CV). No engineered features improved the selected model in this search.

| Metric | Development OOF, threshold 0.50 | Final holdout, threshold 0.41 |
|---|---:|---:|
| Accuracy | 80.67% | **80.77%** |
| Precision | 67.78% | 63.52% |
| Churn recall | 51.77% | 64.71% |
| F1-score | 58.70% | 64.11% |
| ROC-AUC | 84.63% | 85.78% |
| MCC | 0.4710 | 0.5098 |

Final holdout confusion matrix (TN, FP, FN, TP): `896, 139, 132, 242`.

Recorded runtime: Python 3.13.14, TensorFlow 2.20.0, XGBoost 3.4.1, CatBoost 1.2.10. The project requirements target Python 3.11/3.12; reproducing there can produce small training differences, so rerun and report those actual metrics rather than copying this run's score.

## Comparison and limitations

| Reference | Accuracy | Precision | Churn recall | F1 | ROC-AUC | MCC | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| Current model (user-provided) | 78.35% | 58.48% | 63.64% | 60.95% | 84.28% | 0.4609 | Not rerun; its split details/predictions were not included. |
| Proposed CatBoost candidate | 80.77% | 63.52% | 64.71% | 64.11% | 85.78% | 0.5098 | Actual result on the newly reserved 20% holdout (seed 20261008). |
| Base paper benchmark (user-provided) | 95.59% | — | — | — | — | — | Reference figure; not reproduced in this project run. |

The numerical gap versus the supplied baseline is +2.42 percentage points, but it is **not a paired apples-to-apples gain** because the supplied baseline split is unverified and the proposed model uses a separate predeclared holdout. The requested 95.59% target is missed by 14.82 points.

Class weighting raised churn recall in several CV configurations but reduced accuracy; the best accuracy candidate was unweighted. The result is consistent with a difficult, imbalanced small tabular dataset and does not prove that 95.59% is achievable without a different (and possibly contaminated) evaluation procedure.

A preliminary seed-42 smoke test was retired and is not used in this report. The final report uses the seed-20261008 holdout once, after CV selection. Do not tune on this final test result. Further experimentation must remain CV-only unless a genuinely fresh evaluation protocol is reserved in advance.

## Reproduce

From `ml_backend` with Python 3.12 x64 and requirements installed:

```powershell
python experiment_tabular.py --folds 5 --epochs 80
```

The script saves CV logs and the selected CatBoost candidate under `comparison_runs/`; it does not overwrite the existing `model/` directory or switch the Flask API. See `comparison_runs/xgb_cat_dnn_20261008T092934Z/` for the run's CV/test report, predictions, and saved candidate model.
