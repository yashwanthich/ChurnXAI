"""Leakage-controlled CV comparison of XGBoost, CatBoost, and DNN.

Uses the original IBM Telco CSV. The 20% stratified test set is isolated from
preprocessing, sampling, tuning, model/threshold selection, and early stopping.
Candidate/config selection occurs only on the 80% development set with 5-fold
stratified CV. Only the preselected champion is evaluated on the holdout test.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import json, hashlib, itertools, warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

BASE=Path(__file__).resolve().parent
CSV=BASE/'data'/'exl.csv'
FEATURES=['gender','SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges']
NUMERIC=['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
CATEGORICAL=[c for c in FEATURES if c not in NUMERIC]
SEED=42
FOLDS=5
BASELINE_RECALL_FLOOR=0.6364  # current model recall supplied by user; avoid lowering recall when tuning threshold

# Compact, predeclared search space. All configurations are evaluated on the same CV folds.
CONFIGS=[
 # XGBoost: tune depth, shrinkage, regularization, class weighting, and derived features.
 {'name':'xgb_d2_lr02_unweighted','family':'XGBoost','engineered':False,'depth':2,'learning_rate':.02,'rounds':1400,'min_child_weight':5,'reg_lambda':8.0,'scale_pos_weight':1.0},
 {'name':'xgb_d3_lr03_unweighted','family':'XGBoost','engineered':False,'depth':3,'learning_rate':.03,'rounds':1200,'min_child_weight':4,'reg_lambda':5.0,'scale_pos_weight':1.0},
 {'name':'xgb_d4_lr03_engineered','family':'XGBoost','engineered':True,'depth':4,'learning_rate':.03,'rounds':1400,'min_child_weight':5,'reg_lambda':8.0,'scale_pos_weight':1.0},
 {'name':'xgb_d3_weighted_engineered','family':'XGBoost','engineered':True,'depth':3,'learning_rate':.03,'rounds':1400,'min_child_weight':5,'reg_lambda':8.0,'scale_pos_weight':'balanced'},
 {'name':'xgb_d2_weighted_raw','family':'XGBoost','engineered':False,'depth':2,'learning_rate':.02,'rounds':1400,'min_child_weight':6,'reg_lambda':10.0,'scale_pos_weight':'balanced'},
 # CatBoost: native categorical handling; compare depth, class weighting and feature engineering.
 {'name':'cat_d4_unweighted_raw','family':'CatBoost','engineered':False,'depth':4,'learning_rate':.03,'rounds':1600,'l2_leaf_reg':5.0,'class_weight':None},
 {'name':'cat_d5_unweighted_engineered','family':'CatBoost','engineered':True,'depth':5,'learning_rate':.03,'rounds':1600,'l2_leaf_reg':7.0,'class_weight':None},
 {'name':'cat_d6_unweighted_engineered','family':'CatBoost','engineered':True,'depth':6,'learning_rate':.03,'rounds':1400,'l2_leaf_reg':9.0,'class_weight':None},
 {'name':'cat_d4_balanced_engineered','family':'CatBoost','engineered':True,'depth':4,'learning_rate':.03,'rounds':1600,'l2_leaf_reg':7.0,'class_weight':'Balanced'},
 {'name':'cat_d5_balanced_raw','family':'CatBoost','engineered':False,'depth':5,'learning_rate':.03,'rounds':1600,'l2_leaf_reg':9.0,'class_weight':'Balanced'},
 {'name':'cat_d4_sqrtbalanced_engineered','family':'CatBoost','engineered':True,'depth':4,'learning_rate':.05,'rounds':1400,'l2_leaf_reg':7.0,'class_weight':'SqrtBalanced'},
 # DNN: include the supplied architecture's layer/dropout pattern and class-weight variants.
 {'name':'dnn_currentstyle_weighted','family':'DNN','engineered':False,'units':[128,64,32],'dropouts':[.35,.25,0.0],'learning_rate':.001,'weighting':'balanced'},
 {'name':'dnn_currentstyle_unweighted','family':'DNN','engineered':False,'units':[128,64,32],'dropouts':[.35,.25,0.0],'learning_rate':.001,'weighting':'none'},
 {'name':'dnn_milder_dropout_weighted','family':'DNN','engineered':False,'units':[128,64,32],'dropouts':[.20,.20,.15],'learning_rate':.001,'weighting':'balanced'},
 {'name':'dnn_wide_engineered_weighted','family':'DNN','engineered':True,'units':[256,128,64],'dropouts':[.40,.30,.20],'learning_rate':.0005,'weighting':'balanced'},
 {'name':'dnn_compact_weighted','family':'DNN','engineered':True,'units':[64,32],'dropouts':[.20,.15],'learning_rate':.0005,'weighting':'balanced'},
]

def clean_frame(df):
    if df.shape!=(7043,21): raise ValueError(f'Expected original IBM Telco shape (7043,21), got {df.shape}')
    if df.customerID.duplicated().any(): raise ValueError('Duplicate customerID values; stopping.')
    if not df.Churn.isin(['Yes','No']).all(): raise ValueError('Invalid Churn labels.')
    x=df[FEATURES].copy()
    raw_total=x['TotalCharges'].astype(str).str.strip().replace('',np.nan)
    x['TotalCharges']=pd.to_numeric(raw_total,errors='coerce')
    zero_tenure=x['TotalCharges'].isna() & pd.to_numeric(x['tenure'],errors='raise').eq(0)
    x.loc[zero_tenure,'TotalCharges']=0.0
    y=(df['Churn']=='Yes').astype('int32').to_numpy()
    return x,y,int(zero_tenure.sum())

def engineer(x):
    z=x.copy()
    z['tenure_band']=pd.cut(pd.to_numeric(z['tenure'],errors='coerce'),[-1,12,24,48,72],labels=['0-12','13-24','25-48','49-72']).astype('object')
    z['service_count']=np.column_stack([(z[c].astype(str)=='Yes').astype('int8') for c in ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']]).sum(axis=1)
    tenure=pd.to_numeric(z['tenure'],errors='coerce').to_numpy(dtype=float)
    total=pd.to_numeric(z['TotalCharges'],errors='coerce').to_numpy(dtype=float)
    monthly=pd.to_numeric(z['MonthlyCharges'],errors='coerce').to_numpy(dtype=float)
    z['avg_charge_per_tenure']=np.where(tenure>0,total/np.maximum(tenure,1),monthly)
    return z

def get_features(x,config): return engineer(x) if config['engineered'] else x.copy()

def preprocessor(x,dense):
    numeric=[c for c in x.columns if pd.api.types.is_numeric_dtype(x[c])]
    categorical=[c for c in x.columns if c not in numeric]
    cat=OneHotEncoder(handle_unknown='ignore',sparse_output=not dense)
    return ColumnTransformer([
      ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),
      ('cat',cat,categorical),
    ],sparse_threshold=0.0 if dense else 0.3)

def dnn_model(width,config,seed):
    tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
    layers=[tf.keras.layers.Input((width,))]
    for units,dropout in zip(config['units'],config['dropouts']):
        layers.append(tf.keras.layers.Dense(units,activation='relu'))
        if dropout>0: layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(tf.keras.layers.Dense(1,activation='sigmoid'))
    m=tf.keras.Sequential(layers)
    m.compile(optimizer=tf.keras.optimizers.Adam(config['learning_rate']),loss='binary_crossentropy',metrics=[tf.keras.metrics.AUC(name='auc')])
    return m

def class_weights(y):
    w=compute_class_weight(class_weight='balanced',classes=np.array([0,1]),y=y)
    return {0:float(w[0]),1:float(w[1])}

def create_estimator(config,seed,rounds=None,positive_weight=None,early_stop=True):
    n=int(rounds or config['rounds'])
    if config['family']=='XGBoost':
        ratio=config['scale_pos_weight']
        if ratio=='balanced':
            if positive_weight is None: raise ValueError('Training-fold class ratio is required for weighted XGBoost.')
            ratio=positive_weight
        return XGBClassifier(objective='binary:logistic',eval_metric='auc',tree_method='hist',device='cpu',
            n_estimators=n,max_depth=config['depth'],learning_rate=config['learning_rate'],
            min_child_weight=config['min_child_weight'],subsample=.85,colsample_bytree=.85,
            reg_lambda=config['reg_lambda'],scale_pos_weight=float(ratio),
            early_stopping_rounds=70,n_jobs=4,random_state=seed,verbosity=0)
    if config['family']=='CatBoost':
        params=dict(loss_function='Logloss',eval_metric='AUC',iterations=n,
            depth=config['depth'],learning_rate=config['learning_rate'],l2_leaf_reg=config['l2_leaf_reg'],
            auto_class_weights=config['class_weight'],random_seed=seed,thread_count=4,
            allow_writing_files=False,verbose=False)
        if early_stop: params.update(od_type='Iter',od_wait=70)
        return CatBoostClassifier(**params)
    raise ValueError(config['family'])

def metric_values(y,p,threshold=.5):
    p=np.asarray(p).ravel();pred=(p>=threshold).astype(int)
    return {'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),
            'roc_auc':float(roc_auc_score(y,p)),'mcc':float(matthews_corrcoef(y,pred))}

def fit_fold(config,x,y,fit_idx,eval_idx,seed,epochs):
    # Hold out an inner early-stopping subset from fold training; outer eval rows are never used for stopping.
    core_idx,stop_idx=train_test_split(fit_idx,test_size=.15,stratify=y[fit_idx],random_state=seed)
    X=get_features(x,config)
    family=config['family']
    if family=='CatBoost':
        train=X.iloc[core_idx].copy();stop=X.iloc[stop_idx].copy();evaluation=X.iloc[eval_idx].copy()
        for col in [c for c in X.columns if c not in NUMERIC and c not in ['service_count','avg_charge_per_tenure']]:
            train[col]=train[col].fillna('Missing').astype(str);stop[col]=stop[col].fillna('Missing').astype(str);evaluation[col]=evaluation[col].fillna('Missing').astype(str)
        cats=[c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c])]
        model=create_estimator(config,seed)
        model.fit(train,y[core_idx],cat_features=cats,eval_set=(stop,y[stop_idx]),early_stopping_rounds=70,verbose=False)
        best_iteration=getattr(model,'best_iteration_',None)
        best_round=max(1,int(best_iteration+1 if best_iteration is not None else config['rounds']))
        pred=model.predict_proba(evaluation)[:,1]
        return pred,best_round
    dense=(family=='DNN')
    prep=preprocessor(X,dense)
    xcore=prep.fit_transform(X.iloc[core_idx]).astype('float32')
    xstop=prep.transform(X.iloc[stop_idx]).astype('float32')
    xevaluation=prep.transform(X.iloc[eval_idx]).astype('float32')
    if family=='DNN':
        model=dnn_model(xcore.shape[1],config,seed)
        cw=class_weights(y[core_idx]) if config['weighting']=='balanced' else None
        hist=model.fit(xcore,y[core_idx],validation_data=(xstop,y[stop_idx]),epochs=epochs,batch_size=32,class_weight=cw,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_auc',mode='max',patience=9,restore_best_weights=True),
                       tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=4,min_lr=1e-5)],verbose=0)
        pred=model.predict(xevaluation,verbose=0).ravel()
        best_round=max(1,int(np.argmax(hist.history['val_auc'])+1))
    else:
        positive_weight=float(np.sum(y[core_idx]==0)/max(1,np.sum(y[core_idx]==1)))
        model=create_estimator(config,seed,positive_weight=positive_weight)
        model.fit(xcore,y[core_idx],eval_set=[(xstop,y[stop_idx])],verbose=False)
        best_iteration=getattr(model,'best_iteration',None)
        best_round=max(1,int(best_iteration+1 if best_iteration is not None else config['rounds']))
        pred=model.predict_proba(xevaluation)[:,1]
    return pred,best_round

def final_fit(config,x,y,dev_idx,train_rounds,seed):
    X=get_features(x,config);family=config['family']
    if family=='CatBoost':
        train=X.iloc[dev_idx].copy()
        for col in [c for c in X.columns if c not in NUMERIC and c not in ['service_count','avg_charge_per_tenure']]:
            train[col]=train[col].fillna('Missing').astype(str)
        cats=[c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c])]
        model=create_estimator(config,seed,train_rounds,early_stop=False)
        model.fit(train,y[dev_idx],cat_features=cats,verbose=False)
        return model,None
    dense=(family=='DNN');prep=preprocessor(X,dense)
    xdev=prep.fit_transform(X.iloc[dev_idx]).astype('float32')
    if family=='DNN':
        model=dnn_model(xdev.shape[1],config,seed)
        cw=class_weights(y[dev_idx]) if config['weighting']=='balanced' else None
        model.fit(xdev,y[dev_idx],epochs=int(train_rounds),batch_size=32,class_weight=cw,verbose=0)
    else:
        positive_weight=float(np.sum(y[dev_idx]==0)/max(1,np.sum(y[dev_idx]==1)))
        model=create_estimator(config,seed,train_rounds,positive_weight=positive_weight)
        model.set_params(early_stopping_rounds=None)
        model.fit(xdev,y[dev_idx],verbose=False)
    return model,prep

def predict(model,prep,config,x):
    X=get_features(x,config)
    if config['family']=='CatBoost':
        X=X.copy()
        for col in [c for c in X.columns if c not in NUMERIC and c not in ['service_count','avg_charge_per_tenure']]:X[col]=X[col].fillna('Missing').astype(str)
        return model.predict_proba(X)[:,1]
    tx=prep.transform(X).astype('float32')
    if config['family']=='DNN':return model.predict(tx,verbose=0).ravel()
    return model.predict_proba(tx)[:,1]

def choose_threshold(y,probs):
    # Threshold tuned only on development out-of-fold probabilities, not on final test.
    candidates=np.arange(.10,.901,.005)
    eligible=[]
    for t in candidates:
        m=metric_values(y,probs,t)
        if m['recall']+1e-12>=BASELINE_RECALL_FLOOR:eligible.append((m['accuracy'],m['mcc'],m['f1'],-abs(t-.5),float(t),m))
    if not eligible:
        return .5,metric_values(y,probs,.5)
    chosen=max(eligible,key=lambda x:x[:4])
    return chosen[4],chosen[5]

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folds',type=int,default=FOLDS);ap.add_argument('--epochs',type=int,default=80)
    ap.add_argument('--quick',action='store_true',help='2 folds, smaller configs/epochs for smoke testing only')
    args=ap.parse_args()
    if args.folds<3 or args.folds>10:ap.error('--folds must be 3 to 10')
    df=pd.read_csv(CSV);x,y,blank_zero=clean_frame(df)
    # Fix this split before any CV/tuning. Test is only read after model+threshold are frozen.
    test_seed=20261008  # New holdout seed: the earlier smoke-test holdout is retired.
    dev_idx,test_idx=train_test_split(np.arange(len(y)),test_size=.20,stratify=y,random_state=test_seed)
    folds=args.folds
    configs=CONFIGS[:]
    if args.quick:
        folds=3;args.epochs=min(args.epochs,15);configs=[CONFIGS[1],CONFIGS[5],CONFIGS[11]]
    cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=SEED)
    run=BASE/'comparison_runs'/('xgb_cat_dnn_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    run.mkdir(parents=True,exist_ok=False)
    summaries=[];oof_probabilities={};rounds_by_config={}
    tf.keras.utils.set_random_seed(SEED)
    for ci,config in enumerate(configs,1):
        print(f"\nCONFIG {ci}/{len(configs)} {config['name']}",flush=True)
        oof=np.full(len(y),np.nan,dtype=float);fold_records=[];rounds=[]
        for fold,(train_pos,eval_pos) in enumerate(cv.split(dev_idx,y[dev_idx]),1):
            fit_idx=dev_idx[train_pos];eval_idx=dev_idx[eval_pos]
            pred,best_round=fit_fold(config,x,y,fit_idx,eval_idx,SEED+fold,args.epochs)
            oof[eval_idx]=pred;rounds.append(best_round)
            m=metric_values(y[eval_idx],pred,.5)
            fold_records.append({'fold':fold,'metrics_at_0_5':m,'early_stopping_rounds_or_epochs':best_round})
            print(f" fold {fold}/{folds}: acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} recall={m['recall']:.4f} stop={best_round}",flush=True)
        if np.isnan(oof[dev_idx]).any():raise RuntimeError('Missing out-of-fold development predictions')
        oof_m=metric_values(y[dev_idx],oof[dev_idx],.5)
        record={'config':config,'cv_oof_metrics_threshold_0_5':oof_m,
                'fold_mean_accuracy':float(np.mean([r['metrics_at_0_5']['accuracy'] for r in fold_records])),
                'fold_sd_accuracy':float(np.std([r['metrics_at_0_5']['accuracy'] for r in fold_records],ddof=1)),
                'folds':fold_records,'median_best_rounds_or_epochs':int(np.median(rounds))}
        summaries.append(record);oof_probabilities[config['name']]=oof.copy();rounds_by_config[config['name']]=int(np.median(rounds))
        (run/'cv_results.json').write_text(json.dumps(summaries,indent=2))
        print(' OOF:',json.dumps(oof_m),flush=True)
    # Select by development-only cross-validated accuracy, F1 and ROC-AUC (not test).
    selected=max(summaries,key=lambda r:(r['cv_oof_metrics_threshold_0_5']['accuracy'],r['cv_oof_metrics_threshold_0_5']['f1'],r['cv_oof_metrics_threshold_0_5']['roc_auc']))
    (run/'cv_summary.json').write_text(json.dumps(summaries,indent=2))
    if args.quick:
        print('SMOKE CV ONLY: final test was not evaluated.')
        return
    config=selected['config'];threshold,threshold_oof_metrics=choose_threshold(y[dev_idx],oof_probabilities[config['name']][dev_idx])
    final_rounds=rounds_by_config[config['name']]
    print(f"\nSELECTED BY DEV CV ONLY: {config['name']} | rounds/epochs={final_rounds} | threshold={threshold:.3f}",flush=True)
    print('OOF threshold metrics:',json.dumps(threshold_oof_metrics),flush=True)
    # Fit final champion on all development data; only now use test for a single final evaluation.
    model,prep=final_fit(config,x,y,dev_idx,final_rounds,SEED)
    test_prob=predict(model,prep,config,x.iloc[test_idx])
    test_metrics=metric_values(y[test_idx],test_prob,threshold)
    test_pred=(test_prob>=threshold).astype(int)
    report={
      'dataset':'IBM Telco Customer Churn','dataset_rows':len(df),'dataset_sha256':hashlib.sha256(CSV.read_bytes()).hexdigest(),
      'rows_total_charges_blank_zero_filled':blank_zero,'id_feature_excluded':'customerID',
      'split':{'train_development':len(dev_idx),'test':len(test_idx),'stratified':True,'test_random_state':test_seed},
      'cv':{'folds':folds,'stratified':True,'random_state':SEED,'selection_metrics':'OOF accuracy; F1 and ROC-AUC tie-breaks','all_preprocessing_fit_within_fold':True},
      'selection_rule':'Best development out-of-fold accuracy, then F1, then ROC-AUC; final decision threshold selected from development OOF predictions only subject to churn recall >= provided baseline recall (0.6364).',
      'selected_model':config,'selected_rounds_or_epochs':final_rounds,'selected_threshold':threshold,
      'development_oof_metrics_at_0_5':selected['cv_oof_metrics_threshold_0_5'],
      'development_oof_metrics_at_selected_threshold':threshold_oof_metrics,
      'test_metrics':test_metrics,'test_confusion_matrix_tn_fp_fn_tp':confusion_matrix(y[test_idx],test_pred,labels=[0,1]).ravel().tolist(),
      'test_customer_ids':df.iloc[test_idx].customerID.astype(str).tolist(),
      'current_baseline_user_reported':{'accuracy':.7835,'precision':.5848,'recall':.6364,'f1':.6095,'roc_auc':.8428,'mcc':.4609,'verified':False},
      'base_paper_user_reported_accuracy':.9559,
      'warning':'Test set was evaluated only after CV/model/threshold selection. The earlier seed-42 smoke-test holdout is retired and is not used here. The user-provided baseline and paper values were not reproduced by this script; the baseline split was not supplied, so exact apples-to-apples comparison is unverified.',
      'software':{'python':__import__('sys').version.split()[0],'tensorflow':tf.__version__,'xgboost':__import__('xgboost').__version__,'catboost':__import__('catboost').__version__}
    }
    out=run/'final';out.mkdir()
    if config['family']=='DNN':
        model.save(out/'churn_model.keras');joblib.dump(prep,out/'preprocessor.joblib')
    elif config['family']=='XGBoost':
        model.save_model(out/'xgboost_model.json');joblib.dump(prep,out/'preprocessor.joblib')
    else:
        model.save_model(out/'catboost_model.cbm')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    pred_frame=pd.DataFrame({'customerID':df.iloc[test_idx].customerID.astype(str).to_numpy(),'actual':y[test_idx],
                             'probability':test_prob,'predicted':test_pred})
    pred_frame.to_csv(out/'test_predictions.csv',index=False)
    print('\nFINAL HELD-OUT TEST (selected model only):')
    for k,v in test_metrics.items():print(f'{k}: {v*100:.2f}%' if k!='mcc' else f'{k}: {v:.4f}')
    print('confusion_matrix_tn_fp_fn_tp:',report['test_confusion_matrix_tn_fp_fn_tp'])
    print('OUTPUT_DIR:',run)
    print('Target >=95.59%:', 'REACHED' if test_metrics['accuracy']>=.9559 else 'NOT REACHED; report the actual result, do not select on test or claim success.')

if __name__=='__main__':main()
