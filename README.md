# ChurnXAI – Customer Churn Prediction with Explainable AI

**Project:** Enhanced Customer Churn Prediction Using Deep Learning and Explainable AI

ChurnXAI is a customer churn prediction and explainability platform built using machine learning, deep learning experiments, and Explainable AI techniques. It helps analyze customer churn risk, understand model predictions, and explore factors associated with customer retention.

## Features

- Customer churn prediction through an interactive dashboard.
- XGBoost-based production prediction model.
- Native TreeSHAP explanations for individual predictions.
- Customer-level risk assessment and feature contributions.
- Batch customer scoring support.
- Customer churn distribution and segment analysis.
- Model comparison experiments involving XGBoost, CatBoost, DNN, and ChurnNet-inspired architectures.
- Model performance reports and experiment results.

## Technology Stack

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Python, Flask, Node.js
- **Machine Learning:** XGBoost, CatBoost, TensorFlow/Keras
- **Explainable AI:** XGBoost Native TreeSHAP
- **Data Processing:** Pandas, NumPy, Scikit-learn
- **Visualization:** Dashboard charts and SHAP feature explanations

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- 7,043 customer records
- 21 original columns
- Target variable: Churn
- Customer ID excluded from model training.

**Note:** The original dataset is not included in this public repository. Obtain it from the original dataset source and place it at `ml_backend/data/exl.csv` before running dataset-dependent training and analysis scripts.

## Production Model Performance

The current production model is an XGBoost depth-2 classifier with native TreeSHAP explanations.

| Metric | Held-out Test Result |
|---|---:|
| Accuracy | 80.13% |
| Precision | 62.30% |
| Recall | 63.64% |
| F1-score | 62.96% |
| ROC-AUC | 85.85% |
| MCC | 0.4939 |

These metrics are from the saved held-out evaluation. SHAP explains predictions; it does not improve model accuracy.

## Project Structure

```text
ChurnXAI-project/
├── ml_backend/
│   ├── app.py
│   ├── churnnet_shap_api.py
│   ├── train_model.py
│   ├── train_dnn_experiment.py
│   ├── tune_dnn.py
│   ├── experiment_tabular.py
│   ├── compare_models.py
│   ├── requirements.txt
│   ├── comparison_runs/
│   └── eda/
├── public/
│   ├── index.html
│   ├── retention-flow.html
│   └── churn-breakdown.json
├── server.js
├── README.md
├── COMPARISON_GUIDE.md
└── EXPERIMENT_RESULTS.md
```

## Run Locally

### Prerequisites

- Python 3.12
- Node.js
- Git

### 1. Clone the repository

```bash
git clone https://github.com/yashwanthich/ChurnXAI.git
cd ChurnXAI
```

### 2. Create Python environment

```bash
cd ml_backend
py -3.12 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Start the Flask backend

From the `ml_backend` directory:

```bash
python app.py
```

### 4. Start the Node server

Open another terminal at the project root:

```bash
node server.js
```

### 5. Open the dashboard

[http://localhost:8000/retention-flow.html] (http://localhost:8000/retention-flow.html)

The Flask API is expected on port 8001, while the Node application serves the frontend and proxies API requests.

**Important:** The main prediction API requires the matching saved model and preprocessing artifacts. Dataset-dependent training scripts also require the original dataset. Check `/api/health` and `/api/model-performance` to verify backend availability.

## Research and Experimentation

The repository includes experiments comparing multiple model architectures and configurations.

See:
- `COMPARISON_GUIDE.md`
- `EXPERIMENT_RESULTS.md`

Experimental results are separate from the currently deployed production model. A research candidate should not be considered deployed unless its artifacts and inference pipeline have been integrated.

## Limitations

- Model performance depends on the dataset and evaluation procedure.
- SHAP feature contributions describe model behavior, not causal relationships.
- The demo login is not production-grade authentication.
- No production authorization, database-backed prediction history, or CRM/billing integration is provided.
- The project does not guarantee 96% accuracy or claim superiority over the research paper.

## Future Enhancements

- Secure server-side authentication and role-based access control.
- Database-backed prediction history.
- CRM and billing system integration.
- Further model evaluation and explainability improvements.
- Production deployment with appropriate security controls.

#### Authors

M. Rajesh (24NG5A6105)

CH. Yashwanthi Naga Sai (23NG1A6114)

M. Yasaswi (23NG1A6136)

K. Harshitha (23NG1A6128)

**B.Tech – Artificial Intelligence and Machine Learning**

