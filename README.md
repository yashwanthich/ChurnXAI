# ChurnNet XAI Console — start-to-finish local project

Project: **Enhanced Customer Churn Prediction Using Deep Learning and Explainable AI**

## What is included
- Your IBM Telco CSV, `ml_backend/data/exl.csv` (7,043 rows, 21 columns).
- Offline Dense DNN training with dropout, class weighting, training-only preprocessing.
- Eight-candidate validation-based DNN tuning script, preserving existing models.
- Flask DNN + Kernel SHAP API on 8001; Node static server/API proxy on 8000.
- Login-first dashboard, model accuracy card, complete customer form, real prediction/SHAP API calls, batch CSV scoring, Customer/Manager **demo UI roles**.
- Predictions do NOT fall back to heuristic scoring when the model is unavailable.
- Saved test metrics can be displayed independently of live model/SHAP loading.

**Not included:** trained weights from your computer, your locally generated 75.30% metrics, production authorization, database-backed prediction history, CRM/billing integration or a claim of 96% accuracy. The frontend login is a browser demo and is NOT secure server-side authentication. The app is bound to loopback and should not be deployed publicly.

## 1. Extract to a NEW folder
Do not mix these files with old versions. For example:

```
C:\churn\fresh\ChurnXAI-project\
  server.js
  public\index.html
  public\retention-flow.html
  ml_backend\app.py
  ml_backend\train_model.py
  ml_backend\tune_dnn.py
  ml_backend\requirements.txt
  ml_backend\data\exl.csv
  ml_backend\model\
```
Open the extracted `ChurnXAI-project` in VS Code. Stop old servers first (Ctrl+C), so ports 8000/8001 are free.

Do not create blank files or copy chat text into source files. All required files and CSV are already in this ZIP. Do not rename exl.csv.

## 2. Create Python environment
Prerequisites: Python 3.12 64-bit and Node.js. You already have Python 3.12.10.
In VS Code terminal, from project root:

```powershell
cd ml_backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
These are TERMINAL commands, not content to paste into a .py/.html file. If installation errors, stop and inspect the error rather than continuing.

## 3. Confirm dataset

```powershell
.\.venv\Scripts\python.exe -c "import pandas as pd; print(pd.read_csv('data/exl.csv').shape)"
```
Expected: `(7043, 21)`.

## 4. Train the original DNN once

```powershell
.\.venv\Scripts\python.exe train_model.py
```
Actual Accuracy/Precision/Recall/F1/ROC-AUC print at the end. The script creates model artifacts and `model/metrics.json` plus test_predictions.csv. Accuracy is not guaranteed to equal your earlier run because training may vary.

### Preserve your existing trained model instead
If you want to keep your earlier result without retraining, copy **all** files from your OLD `ml_backend/model` into this new `ml_backend/model`: churn_model.keras, preprocessor.joblib, background.npy, metadata.json, metrics.json and test_predictions.csv. Do not copy old app.py there. Reusing artifacts requires compatible library versions and the matching preprocessing/model pair. Do not manually set accuracy to 75.30 or 96.

## 5. Start Flask — terminal 1
From ml_backend:

```powershell
.\.venv\Scripts\python.exe app.py
```
Keep it running. Python API root `/` has no page and returns 404 normally. Use:

- `http://127.0.0.1:8001/api/health`
- `http://127.0.0.1:8001/api/model-performance`

`trained_dnn_shap` means the model AND explainer loaded. `unavailable` means no live inference; saved evaluation can still work.

## 6. Start Node — terminal 2
From the extracted PROJECT ROOT:

```powershell
node server.js
```
No npm install or Vite is needed for this plain HTML + built-in Node server.

Open **in the browser**:

`http://localhost:8000/`

or `http://localhost:8000/retention-flow.html`.

Do not double-click the HTML, use Live Server, or paste bare file paths into PowerShell. Frontend API calls are same-origin to Node, which proxies to Flask.

## 7. Demo login

Manager: `manager@churnnet.ai` / `manager123`

Customer: `customer@churnnet.ai` / `customer123`

These credentials are PUBLIC DEMO credentials, deliberately not production secrets. UI role separation is not backend access control.

Manager: Overview -> Model Performance card -> Refresh metrics. It reads real saved test metrics.

Enter customer details -> Predict churn risk. DNN probability, prediction, risk, SHAP signed drivers, and suggested retention actions come from the Python API. Recommendations are not guarantees and feature contributions are not causal claims. The five selectable IDs/profile presets are synthetic form examples, not a CRM connection.

Risk thresholds: Low <40%; Medium 40% through 70%; High >70%. The binary prediction uses a separate 50% decision threshold. Set LOW_RISK_THRESHOLD/HIGH_RISK_THRESHOLD before starting Flask to configure risk bands.

## 8. Try tuning without overwriting your model
Stop Python inference while training if your machine needs memory, but keep all files. From ml_backend:

```powershell
.\.venv\Scripts\python.exe tune_dnn.py
```
Eight trials run. Results are saved under `tuning_runs/<timestamp>/`. The chosen candidate is selected on VALIDATION accuracy (F1/AUC tie-breaks). Test results are computed only after selection. It keeps `model/` unchanged. Review final accuracy AND recall/F1; an accuracy gain with a recall loss may not suit retention.

The same earlier test split is reused, so this is a development comparison, NOT fresh independent confirmation. Neither this code nor SHAP guarantees 96% or superiority to the paper. The DNN is NOT a reproduction of the paper's CNN/residual/SE/spatial-attention architecture, and the paper's evaluation protocol differs.

To deploy a reviewed tuned run: stop Python, back up the entire old `model` folder, then copy the chosen run's churn_model.keras, preprocessor.joblib, background.npy, metadata.json, metrics.json and test_predictions.csv into `model`. Never mix artifacts from different runs. Restart Python and refresh metrics. Do NOT select whichever run has the highest test score by repeatedly testing candidates.

## Your Windows DLL policy issue
You previously encountered: `DLL load failed while importing _dynfunc: An Application Control policy has blocked this file`.

This ZIP does NOT remove or bypass that restriction. If it recurs, live DNN/SHAP inference will be unavailable and the UI will clearly say so. Saved accuracy still loads from metrics.json. Training again does not fix a blocked DLL. Ask your device/security administrator to inspect the blocked library and provide an approved environment/installation; do not disable security policies or claim real SHAP works when it does not.

## Validation performed here
- Dataset checked: 7,043 rows, no duplicate IDs, 11 blank TotalCharges (handled by training median).
- Python and JavaScript syntax checks; API proxy and metrics error handling tests.
- Local UI integration tested using a separate browser fixture API (not a trained-model result).
- Full TensorFlow training and real SHAP runtime were NOT executed in this build environment.
- No model weights or fabricated performance metrics are bundled.

## Troubleshooting
- `N/A` accuracy: check `http://localhost:8000/api/model-performance`; ensure both servers run and model/metrics.json exists.
- `Failed to fetch`: use port 8000 URL, not file:// or Live Server; restart Node if necessary.
- Root port 8001 returns 404: normal; use /api/health or /api/model-performance.
- `EADDRINUSE`: old server still owns the port; stop it before restarting.
- TensorFlow import warnings in VS Code: select interpreter `.venv\Scripts\python.exe`; runtime errors are separate.
- Batch SHAP (up to 500): can take several minutes; start with a few rows. Inputs must contain the full feature set from the template.
- Retraining/tuning: training is offline, never per prediction request.

## IBM Telco segment churn charts

The Overview tab now includes four responsive bar charts, matching the supplied 2×2 reference: Contract Type, Payment Method, Internet Service, and Tenure Group. The page loads aggregate counts from `public/churn-breakdown.json`, which is generated from the bundled original `ml_backend/data/exl.csv` with:

```powershell
cd ml_backend
python aggregate_churn_rates.py
```

Current rates (within-group churned / group customers): Contract 42.71%, 11.27%, 2.83%; Payment 45.29%, 15.24%, 16.71%, 19.11%; Internet 18.96%, 41.89%, 7.40%; Tenure 47.44%, 28.71%, 20.39%, 9.51%. Each bar also shows its group size. Tenure bins are non-overlapping: 0–12, 13–24, 25–48, and 49–72 months.

These are descriptive segment churn rates computed from the dataset—not SHAP feature importance values and not causal effects. The static Node server already serves the JSON file; the charts do not depend on the model API being available.


## Additional model search (XGBoost / CatBoost / DNN)

`ml_backend/experiment_tabular.py` performs a five-fold, development-only comparison of 16 predeclared XGBoost, CatBoost, and DNN configurations, with fold-local preprocessing, early stopping, train-fold-only class weighting, feature engineering candidates, and validation-only threshold selection. It reserves a separate final holdout and evaluates only the selected champion once. It does not overwrite `ml_backend/model/`.

Run from `ml_backend` after `pip install -r requirements.txt`:

```powershell
python experiment_tabular.py --folds 5 --epochs 80
```

The recorded result and limitations are in `EXPERIMENT_RESULTS.md`. The search did not reach the paper's user-reported 95.59%; do not claim otherwise. The selected CatBoost artifact is a research candidate, not automatically deployed by the existing DNN-only Flask API.
