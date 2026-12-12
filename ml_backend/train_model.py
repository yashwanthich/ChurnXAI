"""Train offline once; evaluate ONLY on untouched test rows. Run from ml_backend."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import json, hashlib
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

BASE=Path(__file__).resolve().parent
FEATURES=['gender','SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges']
def main():
    tf.keras.utils.set_random_seed(42)
    df=pd.read_csv(BASE/'data/exl.csv')
    if set(['customerID','Churn']+FEATURES)-set(df.columns): raise ValueError('Dataset columns missing')
    if not df.Churn.isin(['Yes','No']).all(): raise ValueError('Invalid churn labels')
    if df.customerID.duplicated().any(): raise ValueError('Duplicate customer IDs: reconcile before training')
    df['TotalCharges']=pd.to_numeric(df['TotalCharges'], errors='coerce')
    y=(df.Churn=='Yes').astype(int)
    development,test=train_test_split(np.arange(len(df)),test_size=.2,stratify=y,random_state=42)
    train,validation=train_test_split(development,test_size=.1875,stratify=y.iloc[development],random_state=42)
    numeric=['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']; categorical=[f for f in FEATURES if f not in numeric]
    pre=ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),('cat',OneHotEncoder(handle_unknown='error',sparse_output=False),categorical)])
    xtr=pre.fit_transform(df.iloc[train][FEATURES]).astype('float32')
    xval=pre.transform(df.iloc[validation][FEATURES]).astype('float32'); xtest=pre.transform(df.iloc[test][FEATURES]).astype('float32')
    model=tf.keras.Sequential([tf.keras.layers.Input((xtr.shape[1],)),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dropout(.35),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dropout(.25),tf.keras.layers.Dense(32,activation='relu'),tf.keras.layers.Dense(1,activation='sigmoid')])
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    w=compute_class_weight('balanced',classes=np.array([0,1]),y=y.iloc[train])
    model.fit(xtr,y.iloc[train].to_numpy(),validation_data=(xval,y.iloc[validation].to_numpy()),epochs=50,batch_size=32,class_weight={0:float(w[0]),1:float(w[1])},callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=7,restore_best_weights=True)],verbose=2)
    p=model.predict(xtest,verbose=0).ravel(); actual=y.iloc[test].to_numpy(); prediction=(p>=.5).astype(int)
    metrics={name:float(fn(actual,prediction)) for name,fn in [('accuracy',accuracy_score),('precision',lambda a,b:precision_score(a,b,zero_division=0)),('recall',lambda a,b:recall_score(a,b,zero_division=0)),('f1',lambda a,b:f1_score(a,b,zero_division=0))]}; metrics['roc_auc']=float(roc_auc_score(actual,p))
    # Independent count check of reported accuracy.
    assert np.isclose(metrics['accuracy'],np.count_nonzero(actual==prediction)/len(actual))
    group_names=list(numeric)
    for name,cats in zip(categorical,pre.named_transformers_['cat'].categories_): group_names.extend([name]*len(cats))
    artifact=BASE/'model';artifact.mkdir(exist_ok=True)
    model.save(artifact/'churn_model.keras');joblib.dump(pre,artifact/'preprocessor.joblib')
    np.save(artifact/'background.npy',xtr[np.random.default_rng(42).choice(len(xtr),min(30,len(xtr)),replace=False)])
    metadata={'features':FEATURES,'encoded_feature_groups':group_names,'categories':{name:list(map(str,cats)) for name,cats in zip(categorical,pre.named_transformers_['cat'].categories_)}}
    (artifact/'metadata.json').write_text(json.dumps(metadata,indent=2))
    report={'metrics':metrics,'confusion_matrix':confusion_matrix(actual,prediction).tolist(),'split':{'train':len(train),'validation':len(validation),'test':len(test)},'prediction_threshold':.5,'dataset_rows':len(df),'missing_total_charges':int(df.TotalCharges.isna().sum()),'dataset_sha256':hashlib.sha256((BASE/'data/exl.csv').read_bytes()).hexdigest(),'evaluation':'Untouched stratified 20% test set; preprocessing fitted only on training rows'}
    (artifact/'metrics.json').write_text(json.dumps(report,indent=2))
    pd.DataFrame({'customerID':df.iloc[test].customerID.to_numpy(),'actual':actual,'probability':p,'predicted':prediction}).to_csv(artifact/'test_predictions.csv',index=False)
    print('\nACTUAL TEST METRICS');print(json.dumps(report,indent=2));print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
if __name__=='__main__':main()
