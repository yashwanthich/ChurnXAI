"""Leakage-controlled DNN vs ChurnNet-inspired CNN academic comparison.
Not an exact reproduction of the paper. No guaranteed accuracy.
Run from ml_backend; saves ONLY to comparison_runs/<timestamp>/.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import argparse,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,matthews_corrcoef,confusion_matrix

BASE=Path(__file__).resolve().parent
FEATURES=['gender','SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges']
NUMERIC=['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
CATEGORICAL=[f for f in FEATURES if f not in NUMERIC]

def preprocessing():
    return ColumnTransformer([
        ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATEGORICAL),
    ])

def residual(x,filters,kernel,name):
    y=tf.keras.layers.Conv1D(filters,kernel,padding='same',activation='relu',name=name+'_conv1')(x)
    y=tf.keras.layers.Conv1D(filters,kernel,padding='same',name=name+'_conv2')(y)
    return tf.keras.layers.Activation('relu',name=name+'_relu')(tf.keras.layers.Add(name=name+'_skip')([x,y]))

def squeeze_excitation(x,filters,name):
    descriptor=tf.keras.layers.GlobalAveragePooling1D(name=name+'_gap')(x)
    descriptor=tf.keras.layers.Dense(max(1,filters//16),activation='relu',name=name+'_dense1')(descriptor)
    descriptor=tf.keras.layers.Dense(filters,activation='sigmoid',name=name+'_dense2')(descriptor)
    weights=tf.keras.layers.Reshape((1,filters),name=name+'_reshape')(descriptor)
    return tf.keras.layers.Multiply(name=name+'_scale')([x,weights])

def spatial_attention(x,width,name):
    # Reduce along the channel axis using standard, serializable Keras layers.
    # Avoid Lambda/custom layers so the exported model can load in the existing API.
    transposed=tf.keras.layers.Permute((2,1),name=name+'_permute')(x)
    avg=tf.keras.layers.GlobalAveragePooling1D(name=name+'_channel_avg')(transposed)
    maximum=tf.keras.layers.GlobalMaxPooling1D(name=name+'_channel_max')(transposed)
    avg=tf.keras.layers.Reshape((width,1),name=name+'_avg_reshape')(avg)
    maximum=tf.keras.layers.Reshape((width,1),name=name+'_max_reshape')(maximum)
    descriptor=tf.keras.layers.Concatenate(axis=-1,name=name+'_concat')([avg,maximum])
    weights=tf.keras.layers.Conv1D(1,7,padding='same',activation='sigmoid',name=name+'_map')(descriptor)
    return tf.keras.layers.Multiply(name=name+'_scale')([x,weights])

def build_model(kind,width,filters,kernel):
    inp=tf.keras.Input((width,),name='encoded_customer')
    if kind=='dnn':
        x=tf.keras.layers.Dense(128,activation='relu')(inp)
        x=tf.keras.layers.Dropout(.35)(x)
        x=tf.keras.layers.Dense(64,activation='relu')(x)
        x=tf.keras.layers.Dropout(.25)(x)
        x=tf.keras.layers.Dense(32,activation='relu')(x)
    else:
        x=tf.keras.layers.Reshape((width,1),name='sequence_view')(inp)
        for stage in range(2):
            prefix=f'stage{stage+1}'
            x=tf.keras.layers.Conv1D(filters,kernel,padding='same',activation='relu',name=prefix+'_stem')(x)
            x=residual(x,filters,kernel,prefix+'_residual')
            x=squeeze_excitation(x,filters,prefix+'_se')
            x=spatial_attention(x,width,prefix+'_spatial')
        x=tf.keras.layers.Flatten(name='flatten')(x)
        x=tf.keras.layers.Dropout(.5,name='dropout')(x)
        x=tf.keras.layers.Dense(128,activation='relu',name='dense')(x)
    output=tf.keras.layers.Dense(1,activation='sigmoid',name='churn_probability')(x)
    model=tf.keras.Model(inp,output,name=kind)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss='binary_crossentropy')
    return model

def metric_values(actual,probability):
    pred=(probability>=.5).astype(int)
    result={'accuracy':float(accuracy_score(actual,pred)),'precision':float(precision_score(actual,pred,zero_division=0)),'recall':float(recall_score(actual,pred)),'f1':float(f1_score(actual,pred,zero_division=0)),'roc_auc':float(roc_auc_score(actual,probability)),'mcc':float(matthews_corrcoef(actual,pred))}
    assert np.isclose(result['accuracy'],np.count_nonzero(actual==pred)/len(actual))
    return result

def prepare_training(x,y,balance,seed):
    if balance=='smoteenn':
        from imblearn.combine import SMOTEENN
        from imblearn.over_sampling import SMOTE
        return (*SMOTEENN(smote=SMOTE(k_neighbors=5,random_state=seed),random_state=seed).fit_resample(x,y),None)
    w=compute_class_weight(class_weight='balanced',classes=np.array([0,1]),y=y)
    return x,y,{0:float(w[0]),1:float(w[1])}

def fit_model(kind,width,x,y,xval,yval,args,seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model=build_model(kind,width,args.filters,args.kernel)
    history=model.fit(x,y,validation_data=(xval,yval),epochs=args.epochs,batch_size=32,class_weight=args.weights,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=6,restore_best_weights=True)],verbose=2)
    return model,len(history.history['loss'])

def export(model,pre,xtrain,report,out):
    out.mkdir(parents=True,exist_ok=True)
    model.save(out/'churn_model.keras');joblib.dump(pre,out/'preprocessor.joblib')
    groups=list(NUMERIC)
    for name,cats in zip(CATEGORICAL,pre.named_transformers_['cat'].categories_):groups.extend([name]*len(cats))
    metadata={'features':FEATURES,'encoded_feature_groups':groups,'categories':{name:list(map(str,cats)) for name,cats in zip(CATEGORICAL,pre.named_transformers_['cat'].categories_)}}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    np.save(out/'background.npy',xtrain[np.random.default_rng(42).choice(len(xtrain),min(30,len(xtrain)),replace=False)])
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds',type=int,default=10)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--filters',type=int,default=128)
    parser.add_argument('--kernel',type=int,default=5)
    parser.add_argument('--balance',choices=['class_weight','smoteenn'],default='class_weight')
    parser.add_argument('--smoke-test',action='store_true',help='Model construction/serialization only; no training or performance claims.')
    args=parser.parse_args()
    if not 2<=args.folds<=10 or args.epochs<1 or args.filters<16 or args.kernel<1:parser.error('Use folds 2–10, positive epochs/kernel, filters >=16.')
    if args.smoke_test:
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            for kind in ['dnn','churnnet_inspired']:
                model=build_model(kind,45,args.filters,args.kernel)
                x=np.zeros((2,45),dtype='float32');before=model(x,training=False).numpy()
                file=Path(directory)/(kind+'.keras');model.save(file)
                reloaded=tf.keras.models.load_model(file,compile=False)
                np.testing.assert_allclose(before,reloaded(x,training=False).numpy(),rtol=1e-5,atol=1e-6)
                assert before.shape==(2,1)
                print('PASS: construction, prediction shape, save/load:',kind)
        return
    csv=BASE/'data/exl.csv';df=pd.read_csv(csv)
    missing=set(FEATURES+['Churn','customerID'])-set(df.columns)
    if missing:raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.customerID.duplicated().any() or not df.Churn.isin(['Yes','No']).all():raise ValueError('Duplicate customer IDs or invalid labels.')
    df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
    if df[CATEGORICAL].isna().any().any():raise ValueError('Unexpected missing categorical values.')
    y=(df.Churn=='Yes').astype(int).to_numpy()
    development,test=train_test_split(np.arange(len(df)),test_size=.2,stratify=y,random_state=42)
    finaltrain,finalval=train_test_split(development,test_size=.1875,stratify=y[development],random_state=42)
    out=BASE/'comparison_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True)
    settings={'folds':args.folds,'epochs':args.epochs,'filters':args.filters,'kernel':args.kernel,'balance':args.balance,'prediction_threshold':.5,
              'scope':'ChurnNet-inspired architecture, NOT an exact author-code reproduction. No guaranteed accuracy.',
              'test_caveat':'Uses the same split previously inspected in the project; development comparison, not fresh independent confirmation.'}
    (out/'experiment_settings.json').write_text(json.dumps(settings,indent=2))
    kinds=['dnn','churnnet_inspired'];cv={kind:[] for kind in kinds}
    # All model settings fixed BEFORE test access; same fold membership for both models.
    splitter=StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=42)
    for fold,(trainpos,evalpos) in enumerate(splitter.split(development,y[development]),1):
        foldtrain,earlystop=train_test_split(development[trainpos],test_size=.15,stratify=y[development[trainpos]],random_state=42+fold)
        foldeval=development[evalpos]
        pre=preprocessing();xtrain=pre.fit_transform(df.iloc[foldtrain][FEATURES]).astype('float32')
        xval=pre.transform(df.iloc[earlystop][FEATURES]).astype('float32');xeval=pre.transform(df.iloc[foldeval][FEATURES]).astype('float32')
        balanced_x,balanced_y,weights=prepare_training(xtrain,y[foldtrain],args.balance,42+fold)
        args.weights=weights
        for kind in kinds:
            print(f'\nFOLD {fold}/{args.folds} | {kind}',flush=True)
            model,epochs=fit_model(kind,xtrain.shape[1],balanced_x,balanced_y,xval,y[earlystop],args,42+fold)
            probabilities=model.predict(xeval,verbose=0).ravel()
            entry={'fold':fold,'epochs_run':epochs,'metrics':metric_values(y[foldeval],probabilities)}
            cv[kind].append(entry);print('CV held-out fold:',json.dumps(entry['metrics']),flush=True)
            (out/'cv_results.json').write_text(json.dumps(cv,indent=2))
    summaries={kind:{name:{'mean':float(np.mean([r['metrics'][name] for r in results])),'std':float(np.std([r['metrics'][name] for r in results],ddof=1))} for name in results[0]['metrics']} for kind,results in cv.items()}
    (out/'cv_summary.json').write_text(json.dumps(summaries,indent=2))
    print('\nCV ACCURACY SUMMARY (development folds only):')
    for kind in kinds:
        summary=summaries[kind]['accuracy'];print(f"{kind}: {summary['mean']*100:.2f}% +/- {summary['std']*100:.2f} percentage points")
    # Final model training uses the same train/validation/test membership as the prior pipeline.
    pre=preprocessing();xtrain=pre.fit_transform(df.iloc[finaltrain][FEATURES]).astype('float32')
    xval=pre.transform(df.iloc[finalval][FEATURES]).astype('float32')
    balanced_x,balanced_y,weights=prepare_training(xtrain,y[finaltrain],args.balance,42);args.weights=weights
    trained={}
    for kind in kinds:
        print('\nFINAL TRAINING:',kind,flush=True)
        model,epochs=fit_model(kind,xtrain.shape[1],balanced_x,balanced_y,xval,y[finalval],args,42)
        # Save both, regardless of their unknown test results.
        dest=out/kind;dest.mkdir();model.save(dest/'churn_model.keras')
        trained[kind]={'epochs_run':epochs,'validation_metrics':metric_values(y[finalval],model.predict(xval,verbose=0).ravel())}
    xtest=pre.transform(df.iloc[test][FEATURES]).astype('float32');test_summary={}
    for kind in kinds:
        model=tf.keras.models.load_model(out/kind/'churn_model.keras',compile=False)
        probability=model.predict(xtest,verbose=0).ravel();m=metric_values(y[test],probability)
        report={'metrics':m,'confusion_matrix':confusion_matrix(y[test],(probability>=.5).astype(int)).tolist(),'split':{'train':len(finaltrain),'validation':len(finalval),'test':len(test)},
                'prediction_threshold':.5,'dataset_rows':len(df),'dataset_sha256':hashlib.sha256(csv.read_bytes()).hexdigest(),'model_kind':kind,'model_parameters':model.count_params(),
                'evaluation':'Same stratified held-out test customers for both pipelines. Preprocessing/resampling fitted only on training partitions.',
                'cv_summary':summaries[kind],'settings':settings,**trained[kind]}
        export(model,pre,xtrain,report,out/kind)
        pd.DataFrame({'customerID':df.iloc[test].customerID.to_numpy(),'actual':y[test],'probability':probability,'predicted':(probability>=.5).astype(int)}).to_csv(out/kind/'test_predictions.csv',index=False)
        test_summary[kind]=m
        print('\nFINAL TEST METRICS:',kind)
        for name,value in m.items():print(f'{name}: {value*100:.2f}%' if name!='mcc' else f'mcc: {value:.4f}')
    (out/'test_comparison.json').write_text(json.dumps(test_summary,indent=2))
    print('\nSaved:',out)
    print('Existing model/ and dashboard were NOT changed. No 96% promise.')
    print('Do not repeat experiments selecting by test score or claim exact paper reproduction.')
    if args.balance=='smoteenn':print('SMOTEENN applied to encoded TRAINING vectors only. One-hot interpolation creates fractional category indicators; disclose this limitation.')

if __name__=='__main__':main()
