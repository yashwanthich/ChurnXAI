import math
from pathlib import Path

import pandas as pd
from flask import Blueprint, jsonify, request

churnnet_shap_bp = Blueprint("churnnet_shap", __name__)

SHAP_DIR = (
    Path(__file__).resolve().parent
    / "comparison_runs"
    / "20261204T064708_722937Z"
    / "churnnet_inspired"
    / "shap_analysis_20261204_01"
)

GLOBAL_FILE = SHAP_DIR / "global_feature_importance.csv"
CUSTOMER_FILE = SHAP_DIR / "individual_customer_explanations_with_values.csv"


def clean_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@churnnet_shap_bp.get("/api/churnnet/global-shap")
def global_shap():
    if not GLOBAL_FILE.is_file():
        return jsonify(error="Global SHAP analysis file is unavailable."), 503

    try:
        data = pd.read_csv(GLOBAL_FILE)
        required = {"feature", "mean_absolute_shap", "mean_signed_shap"}
        if not required.issubset(data.columns):
            return jsonify(error="Global SHAP file has an invalid structure."), 500

        data = data.sort_values("mean_absolute_shap", ascending=False)
        records = [
            {key: clean_value(value) for key, value in row.items()}
            for row in data.to_dict(orient="records")
        ]

        return jsonify({
            "available": True,
            "model": "ChurnNet-inspired",
            "explainer": "SHAP GradientExplainer",
            "sample_count": 200,
            "sampling": "Stratified sample from the held-out test set",
            "importance_method": "Mean absolute grouped SHAP values",
            "direction_method": "Mean signed grouped SHAP values",
            "features": records
        })
    except Exception:
        return jsonify(error="Unable to read global SHAP analysis."), 500


@churnnet_shap_bp.get("/api/churnnet/customer-shap")
def customer_shap():
    customer_id = request.args.get("customer_id", "").strip()

    if not customer_id or len(customer_id) > 64:
        return jsonify(error="Provide a valid customer_id."), 400

    if not CUSTOMER_FILE.is_file():
        return jsonify(error="Individual SHAP analysis file is unavailable."), 503

    try:
        data = pd.read_csv(CUSTOMER_FILE, dtype={"customerID": str})

        required = {"customerID", "actual", "predicted", "probability"}
        if not required.issubset(data.columns):
            return jsonify(error="Individual SHAP file has an invalid structure."), 500

        matches = data[data["customerID"] == customer_id]
        if matches.empty:
            return jsonify(error="Customer ID not found in the 200-customer SHAP sample."), 404

        record = {
            key: clean_value(value)
            for key, value in matches.iloc[0].to_dict().items()
        }

        return jsonify({
            "available": True,
            "model": "ChurnNet-inspired",
            "explanation_method": "SHAP GradientExplainer",
            "explanation_unit": "Model output contribution; not probability points",
            "customer": record
        })
    except Exception:
        return jsonify(error="Unable to read individual SHAP explanation."), 500
