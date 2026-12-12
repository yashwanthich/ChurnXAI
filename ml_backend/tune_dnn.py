"""DNN tuning for the supplied IBM Telco CSV. Does NOT require/import SHAP.
Run in ml_backend. Existing model/ remains unchanged.
Candidates are selected on validation data only, never on test accuracy.
This experiment cannot promise 96% or superiority to a published paper.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, matthews_corrcoef

BASE = Path(__file__).resolve().parent
FEATURES = ['gender','SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges']
NUMERIC = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
CATEGORICAL = [name for name in FEATURES if name not in NUMERIC]
# Keep all candidates within DNN + dropout + class-weighting project scope.
# weight_strength: 1=full balanced weights; smaller values blend weights toward 1.
CONFIGS = [
    {'name':'original_style','units':[128,64,32],'dropout':.35,'lr':.001,'l2':0.,'batch_norm':False,'weight_strength':1.,'batch_size':32},
    {'name':'lighter_dropout','units':[128,64,32],'dropout':.20,'lr':.001,'l2':.0001,'batch_norm':False,'weight_strength':1.,'batch_size':32},
    {'name':'moderate_weights','units':[128,64,32],'dropout':.20,'lr':.001,'l2':.0001,'batch_norm':False,'weight_strength':.5,'batch_size':32},
    {'name':'milder_weights','units':[128,64,32],'dropout':.20,'lr':.001,'l2':.0001,'batch_norm':False,'weight_strength':.25,'batch_size':32},
    {'name':'compact_regularized','units':[64,32],'dropout':.15,'lr':.0005,'l2':.001,'batch_norm':False,'weight_strength':.5,'batch_size':32},
    {'name':'batch_normalized','units':[128,64,32],'dropout':.20,'lr':.0005,'l2':.0001,'batch_norm':True,'weight_strength':.5,'batch_size':64},
    {'name':'wide_regularized','units':[256,128,64],'dropout':.30,'lr':.0005,'l2':.0001,'batch_norm':True,'weight_strength':.5,'batch_size':64},
    {'name':'compact_full_weights','units':[64,32],'dropout':.20,'lr':.001,'l2':.0001,'batch_norm':False,'weight_strength':1.,'batch_size':32},
]

def metrics(actual, probabilities):
    predictions = (probabilities >= .5).astype(int)
    result = {
        'accuracy': float(accuracy_score(actual, predictions)),
        'precision': float(precision_score(actual, predictions, zero_division=0)),
        'recall': float(recall_score(actual, predictions, zero_division=0)),
        'f1': float(f1_score(actual, predictions, zero_division=0)),
        'roc_auc': float(roc_auc_score(actual, probabilities)),
        'mcc': float(matthews_corrcoef(actual, predictions)),
    }
    assert np.isclose(result['accuracy'], np.count_nonzero(actual == predictions) / len(actual))
    return result

def selection_key(record):
    # Accuracy is the user's requested objective. F1 and AUC break ties.
    m = record['validation_metrics']
    return (m['accuracy'], m['f1'], m['roc_auc'])

def build_model(width, config):
    layers = [tf.keras.layers.Input(shape=(width,))]
    for units in config['units']:
        layers.append(tf.keras.layers.Dense(units, kernel_regularizer=tf.keras.regularizers.l2(config['l2'])))
        if config['batch_norm']:
            layers.append(tf.keras.layers.BatchNormalization())
        layers.append(tf.keras.layers.Activation('relu'))
        layers.append(tf.keras.layers.Dropout(config['dropout']))
    layers.append(tf.keras.layers.Dense(1, activation='sigmoid'))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config['lr']), loss='binary_crossentropy')
    return model

def main():
    parser = argparse.ArgumentParser(description='Validation-selected DNN tuning; no guaranteed accuracy.')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--trials', type=int, default=8, choices=range(1,9))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    csv = BASE / 'data' / 'exl.csv'
    df = pd.read_csv(csv)
    missing = set(FEATURES + ['Churn','customerID']) - set(df.columns)
    if missing: raise ValueError(f'Missing dataset columns: {sorted(missing)}')
    if df['customerID'].duplicated().any(): raise ValueError('Duplicate customer IDs: reconcile before splitting.')
    if not df['Churn'].isin(['Yes','No']).all(): raise ValueError('Churn must be Yes / No.')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    for name in NUMERIC:
        df[name] = pd.to_numeric(df[name], errors='raise')
    if df[NUMERIC].isin([np.inf, -np.inf]).any().any(): raise ValueError('Infinite numerical values found.')
    if df[CATEGORICAL].isna().any().any(): raise ValueError('Unexpected missing categorical values.')
    y = (df['Churn'] == 'Yes').astype(int).to_numpy()
    # Same deterministic row split as the original supplied training script.
    development, test = train_test_split(np.arange(len(df)), test_size=.2, stratify=y, random_state=42)
    train, validation = train_test_split(development, test_size=.1875, stratify=y[development], random_state=42)
    pre = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUMERIC),
        ('cat', OneHotEncoder(handle_unknown='error', sparse_output=False), CATEGORICAL),
    ])
    xtrain = pre.fit_transform(df.iloc[train][FEATURES]).astype('float32')
    xvalidation = pre.transform(df.iloc[validation][FEATURES]).astype('float32')
    # Test rows are NOT used during preprocessing fit or candidate selection.
    weights = compute_class_weight(class_weight='balanced', classes=np.array([0,1]), y=y[train])
    out = BASE / 'tuning_runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    joblib.dump(pre, out / 'preprocessor.joblib')
    best = None
    trials = []
    print('No target accuracy is promised. Selecting by VALIDATION accuracy, with F1/AUC tie-breaks.')
    print(f'Train={len(train)} Validation={len(validation)} Test={len(test)}')
    print('Existing model/ files will NOT be changed.')
    for index, config in enumerate(CONFIGS[:args.trials], 1):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        model = build_model(xtrain.shape[1], config)
        class_weights = {i: float(1 + config['weight_strength'] * (weights[i] - 1)) for i in [0,1]}
        print(f"\nTRIAL {index}/{args.trials}: {config['name']} | weights={class_weights}", flush=True)
        history = model.fit(
            xtrain, y[train], validation_data=(xvalidation, y[validation]),
            epochs=args.epochs, batch_size=config['batch_size'], class_weight=class_weights,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=9, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=4, min_lr=.00001),
            ], verbose=2,
        )
        val_probabilities = model.predict(xvalidation, verbose=0).ravel()
        record = {'config': config, 'validation_metrics': metrics(y[validation], val_probabilities), 'epochs_run': len(history.history['loss']), 'class_weights': class_weights}
        trials.append(record)
        print('VALIDATION:', json.dumps(record['validation_metrics']), flush=True)
        if best is None or selection_key(record) > selection_key(best):
            best = record
            model.save(out / 'churn_model.keras')
            pd.DataFrame({'customerID':df.iloc[validation]['customerID'].to_numpy(),'actual':y[validation],'probability':val_probabilities}).to_csv(out/'validation_predictions.csv',index=False)
        (out / 'trials.json').write_text(json.dumps(trials, indent=2), encoding='utf-8')
    # Freeze selection before accessing test predictions. Do not choose a model on test score.
    selected_model = tf.keras.models.load_model(out / 'churn_model.keras', compile=False)
    xtest = pre.transform(df.iloc[test][FEATURES]).astype('float32')
    test_probabilities = selected_model.predict(xtest, verbose=0).ravel()
    test_metrics = metrics(y[test], test_probabilities)
    labels = (test_probabilities >= .5).astype(int)
    groups = list(NUMERIC)
    for name, cats in zip(CATEGORICAL, pre.named_transformers_['cat'].categories_):
        groups.extend([name] * len(cats))
    metadata = {'features':FEATURES,'encoded_feature_groups':groups,'categories':{name:list(map(str,cats)) for name,cats in zip(CATEGORICAL, pre.named_transformers_['cat'].categories_)}}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    np.save(out / 'background.npy', xtrain[np.random.default_rng(42).choice(len(xtrain), min(30,len(xtrain)), replace=False)])
    report = {
        'metrics':test_metrics,'confusion_matrix':confusion_matrix(y[test], labels).tolist(),
        'selected_config':best['config'],'validation_metrics':best['validation_metrics'],
        'selection_rule':'Max validation accuracy; then validation F1; then validation ROC-AUC',
        'prediction_threshold':.5,'dataset_rows':len(df),'missing_total_charges':int(df['TotalCharges'].isna().sum()),
        'dataset_sha256':hashlib.sha256(csv.read_bytes()).hexdigest(),
        'split':{'train':len(train),'validation':len(validation),'test':len(test)},
        'evaluation':'Stratified 20% test split. Preprocessing fitted on training rows only; candidate choice uses validation only.',
        'caveat':'This reuses the earlier test split already inspected in the project. This is a development comparison, not fresh independent confirmation or a reproduced paper result.',
        'explainability_status':'Model and training-only background exported; this script does not run or verify SHAP.',
    }
    pd.DataFrame({'customerID':df.iloc[test]['customerID'].to_numpy(),'actual':y[test],'probability':test_probabilities,'predicted':labels}).to_csv(out/'test_predictions.csv',index=False)
    previous = BASE / 'model' / 'metrics.json'
    if previous.exists():
        try:
            old = json.loads(previous.read_text(encoding='utf-8-sig'))
            if old.get('dataset_sha256') == report['dataset_sha256']:
                report['previous_model_metrics'] = old.get('metrics', {})
                pdiff = (test_metrics['accuracy'] - old['metrics']['accuracy']) * 100
                print(f'Change vs saved model: {pdiff:+.2f} percentage points (development comparison only).')
        except (ValueError, KeyError, TypeError): pass
    (out / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\nFINAL TEST METRICS (not a guaranteed improvement):')
    for name, value in test_metrics.items(): print(f'{name}: {value*100:.2f}%' if name != 'mcc' else f'{name}: {value:.4f}')
    print(f'\nOUTPUT FOLDER: {out}')
    print('Existing dashboard still reads model/metrics.json. Do not replace files until all metrics are reviewed.')
    print('Accuracy may increase while churn recall decreases. Review both.')
    print('Use fresh external data or a properly predeclared evaluation for a strong final improvement claim.')

if __name__ == '__main__':
    main()
