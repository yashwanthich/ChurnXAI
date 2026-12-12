"""Flask API for the selected IBM Telco XGBoost model with native TreeSHAP.

Loads only saved artifacts; it never retrains or substitutes fabricated scores.
XGBoost's native pred_contribs=True returns TreeSHAP values on raw-margin
(log-odds) scale, avoiding the Python SHAP/Numba import path.
"""
import json
import math
import os
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from xgboost import XGBClassifier, DMatrix

BASE = Path(__file__).resolve().parent

def resolve_artifact_dir():
    override = os.environ.get('CHURN_MODEL_DIR')
    if override:
        return Path(override).expanduser().resolve()
    preferred = BASE / 'comparison_runs' / 'xgb_cat_dnn_20261008T100341Z' / 'final'
    if preferred.is_dir():
        return preferred
    runs = sorted((BASE / 'comparison_runs').glob('xgb_cat_dnn_*/final'),
                  key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    for candidate in runs:
        if (candidate / 'xgboost_model.json').is_file() and (candidate / 'preprocessor.joblib').is_file():
            return candidate
    return BASE / 'model'

ART = resolve_artifact_dir()
FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges'
]
NUMERIC = {'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges'}
CATEGORIES = {
    'gender': ['Female', 'Male'],
    'Partner': ['Yes', 'No'], 'Dependents': ['Yes', 'No'],
    'PhoneService': ['Yes', 'No'],
    'MultipleLines': ['Yes', 'No', 'No phone service'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['Yes', 'No', 'No internet service'],
    'OnlineBackup': ['Yes', 'No', 'No internet service'],
    'DeviceProtection': ['Yes', 'No', 'No internet service'],
    'TechSupport': ['Yes', 'No', 'No internet service'],
    'StreamingTV': ['Yes', 'No', 'No internet service'],
    'StreamingMovies': ['Yes', 'No', 'No internet service'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['Yes', 'No'],
    'PaymentMethod': ['Electronic check', 'Mailed check',
                      'Bank transfer (automatic)', 'Credit card (automatic)']
}
ALIASES = {
    'SeniorCitizen': 'seniorCitizen', 'Partner': 'partner', 'Dependents': 'dependents',
    'PhoneService': 'phoneService', 'MultipleLines': 'multipleLines',
    'InternetService': 'internetService', 'OnlineSecurity': 'onlineSecurity',
    'OnlineBackup': 'onlineBackup', 'DeviceProtection': 'deviceProtection',
    'TechSupport': 'techSupport', 'StreamingTV': 'streamingTV',
    'StreamingMovies': 'streamingMovies', 'Contract': 'contract',
    'PaperlessBilling': 'paperlessBilling', 'PaymentMethod': 'paymentMethod',
    'MonthlyCharges': 'monthlyCharges', 'TotalCharges': 'totalCharges'
}

from churnnet_shap_api import churnnet_shap_bp

app = Flask(__name__)
app.register_blueprint(churnnet_shap_bp)
app.config['MAX_CONTENT_LENGTH'] = 65536
model = pre = report = None
load_error = None
lock = threading.Lock()

try:
    model_path = ART / 'xgboost_model.json'
    pre_path = ART / 'preprocessor.joblib'
    report_path = ART / 'report.json'
    if not model_path.is_file() or not pre_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(
            f'Missing XGBoost artifacts in {ART}. Expected xgboost_model.json, '
            'preprocessor.joblib, and report.json from the selected run.'
        )
    model = XGBClassifier()
    model.load_model(model_path)
    pre = joblib.load(pre_path)
    report = json.loads(report_path.read_text(encoding='utf-8-sig'))
    if report.get('selected_model', {}).get('family') != 'XGBoost':
        raise ValueError('The saved report does not identify an XGBoost champion.')
    if list(getattr(pre, 'feature_names_in_', [])) != FEATURES:
        raise ValueError('Saved preprocessor feature order does not match the IBM Telco schema.')
    encoded_names = list(pre.get_feature_names_out())
    if len(encoded_names) != int(getattr(model, 'n_features_in_', -1)):
        raise ValueError('Saved model and preprocessor have different encoded feature counts.')
except Exception as exc:
    load_error = str(exc)

DEFAULT_DECISION = float((report or {}).get('selected_threshold', 0.415))
DECISION_THRESHOLD = float(os.environ.get('CHURN_DECISION_THRESHOLD', DEFAULT_DECISION))
LOW = float(os.environ.get('LOW_RISK_THRESHOLD', '.4'))
HIGH = float(os.environ.get('HIGH_RISK_THRESHOLD', '.7'))
if not 0 <= DECISION_THRESHOLD <= 1:
    raise ValueError('CHURN_DECISION_THRESHOLD must be between 0 and 1.')
if not 0 <= LOW < HIGH <= 1:
    raise ValueError('Risk thresholds must satisfy 0 <= LOW < HIGH <= 1.')


def customer_row(payload):
    if not isinstance(payload, dict):
        raise ValueError('A JSON customer object is required.')
    row = {}
    for feature in FEATURES:
        value = payload.get(feature, payload.get(ALIASES.get(feature, feature)))
        if value is None and feature != 'TotalCharges':
            raise ValueError(f'{feature}: a value is required.')
        if feature in {'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling'} and isinstance(value, bool):
            value = 'Yes' if value else 'No'
        if feature == 'SeniorCitizen':
            if isinstance(value, bool):
                value = int(value)
            elif str(value).lower() in {'yes', 'true'}:
                value = 1
            elif str(value).lower() in {'no', 'false'}:
                value = 0
        if feature in NUMERIC:
            if feature == 'TotalCharges' and (value is None or str(value).strip() == ''):
                value = np.nan
            else:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f'{feature}: a valid number is required.')
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'{feature}: enter a finite nonnegative number.')
            if feature == 'SeniorCitizen' and value not in (0, 1):
                raise ValueError('SeniorCitizen must be 0 or 1.')
            if feature == 'tenure' and (value % 1 or value > 72):
                raise ValueError('tenure must be a whole number from 0 to 72 months.')
        else:
            value = str(value).strip()
            if value not in CATEGORIES[feature]:
                raise ValueError(f'{feature}: unsupported value {value!r}.')
        row[feature] = value
    if row['PhoneService'] == 'No':
        row['MultipleLines'] = 'No phone service'
    elif row['MultipleLines'] == 'No phone service':
        raise ValueError('MultipleLines cannot be "No phone service" when PhoneService is Yes.')
    if row['InternetService'] == 'No':
        for feature in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                        'TechSupport', 'StreamingTV', 'StreamingMovies']:
            row[feature] = 'No internet service'
    else:
        for feature in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                        'TechSupport', 'StreamingTV', 'StreamingMovies']:
            if row[feature] == 'No internet service':
                raise ValueError(f'{feature} cannot be "No internet service" when InternetService is active.')
    if pd.isna(row['TotalCharges']) and row['tenure'] == 0:
        row['TotalCharges'] = 0.0
    return row


def feature_for_encoded_name(name):
    for feature in FEATURES:
        if name == f'num__{feature}' or name == f'cat__{feature}' or name.startswith(f'cat__{feature}_'):
            return feature
    raise ValueError(f'Could not map encoded feature name {name!r} to a source feature.')


def native_treeshap(encoded, row, probability):
    # XGBoost native pred_contribs computes exact TreeSHAP on raw-margin/log-odds scale.
    names = list(pre.get_feature_names_out())
    with lock:
        contribution_matrix = model.get_booster().predict(DMatrix(encoded), pred_contribs=True)
    vals = np.asarray(contribution_matrix, dtype=float).reshape(-1)
    if len(vals) != len(names) + 1:
        raise ValueError('XGBoost TreeSHAP contribution count does not match encoded features.')
    grouped = {feature: 0.0 for feature in FEATURES}
    for encoded_name, value in zip(names, vals[:-1]):
        grouped[feature_for_encoded_name(encoded_name)] += float(value)
    base_margin = float(vals[-1])
    clipped = min(max(float(probability), 1e-12), 1 - 1e-12)
    predicted_margin = math.log(clipped / (1.0 - clipped))
    residual = predicted_margin - base_margin - sum(grouped.values())
    contributions = []
    for feature, impact in grouped.items():
        direction = 'raises' if impact > 0 else 'lowers' if impact < 0 else 'does not materially change'
        contributions.append({
            'feature': feature, 'value': row[feature], 'impact': impact,
            'contribution': impact, 'unit': 'log_odds',
            'direction': direction,
            'explanation': f'{feature} = {row[feature]}; this signal {direction} the model churn score (log-odds) relative to its baseline. This is an association, not a cause.'
        })
    contributions.sort(key=lambda item: abs(item['impact']), reverse=True)
    return base_margin, predicted_margin, residual, contributions


def recommendations_for(contributions):
    suggestions = {
        'Contract': 'Discuss whether a longer-term plan fits the customer’s needs.',
        'MonthlyCharges': 'Review plan fit, affordability, and available pricing options.',
        'TechSupport': 'Offer help with technical issues and support options.',
        'OnlineSecurity': 'Review whether suitable online security services are needed.',
        'tenure': 'Offer onboarding or a proactive check-in for a newer customer.',
        'PaymentMethod': 'Discuss convenient payment options and billing questions.',
        'InternetService': 'Check service quality and whether the current plan meets needs.'
    }
    return [suggestions[c['feature']] for c in contributions if c['impact'] > 0 and c['feature'] in suggestions][:5]


@app.get('/api/health')
def health():
    ready = model is not None and pre is not None and report is not None
    return jsonify(status='ok' if ready else 'model_unavailable',
                   engine_mode='xgboost_treeshap' if ready else 'unavailable',
                   model_dir=str(ART), message=None if ready else load_error)


@app.get('/api/model-performance')
def performance():
    if not report:
        return jsonify(available=False, message='Saved evaluation report is unavailable: ' + str(load_error)), 503
    metrics = report.get('test_metrics', {})
    split = report.get('split', {})
    accuracy = metrics.get('accuracy')
    test_count = split.get('test')
    if (isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)) or
            not math.isfinite(accuracy) or not 0 <= accuracy <= 1 or
            isinstance(test_count, bool) or not isinstance(test_count, int) or test_count < 1):
        return jsonify(available=False, message='The saved report is missing valid held-out test metrics.'), 503
    return jsonify({
        'available': True,
        'algorithm': 'XGBoost depth-2 classifier + XGBoost-native TreeSHAP',
        'engine_mode': 'xgboost_treeshap',
        'inference_available': model is not None and pre is not None,
        'load_error': load_error,
        'source': 'Saved held-out test evaluation: report.json',
        'metrics': metrics,
        'split': split,
        'selected_threshold': report.get('selected_threshold', DECISION_THRESHOLD),
        'risk_thresholds': {'low_below': LOW, 'high_above': HIGH},
        'message': 'Actual saved held-out evaluation; SHAP explains predictions and does not increase accuracy.'
    })


@app.post('/api/predict')
def predict():
    if model is None or pre is None:
        return jsonify(error='Saved XGBoost artifacts are unavailable. Check /api/health.', load_error=load_error), 503
    payload = request.get_json(silent=True)
    try:
        row = customer_row(payload)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        raw = pd.DataFrame([row], columns=FEATURES)
        encoded = pre.transform(raw)
        probability = float(model.predict_proba(encoded)[:, 1][0])
        base_margin, predicted_margin, residual, contributions = native_treeshap(encoded, row, probability)
        band = 'Low' if probability < LOW else 'Medium' if probability <= HIGH else 'High'
        positive = [c for c in contributions if c['impact'] > 0]
        recommendations = recommendations_for(positive)
        churn = probability >= DECISION_THRESHOLD
        recommendation = ('Suggested: ' + '; '.join(recommendations)) if recommendations else 'Maintain engagement and monitor; recommendations are not guaranteed outcomes.'
        return jsonify({
            'customerId': str(payload.get('customerId', payload.get('customerID', 'Customer'))),
            'prediction': 'Churn' if churn else 'No Churn',
            'probability': probability, 'decisionThreshold': DECISION_THRESHOLD,
            'riskBand': band, 'risk_level': band,
            'explanation_method': 'XGBoost native TreeSHAP (raw-margin/log-odds scale)',
            'explanation_unit': 'log_odds', 'engine_mode': 'xgboost_treeshap',
            'base_value': base_margin, 'predicted_log_odds': predicted_margin,
            'additivity_residual': residual,
            'topDrivers': contributions[:6], 'explanation': contributions,
            'reasons': [c['explanation'] for c in positive[:5]],
            'recommendations': recommendations, 'recommendation': recommendation,
            'riskThresholds': {'lowBelow': LOW, 'highAbove': HIGH}
        })
    except Exception:
        app.logger.exception('Prediction or native TreeSHAP failed')
        return jsonify(error='Prediction or explanation failed. See the Python terminal for details.'), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8001, debug=False)