"""Data, preprocessing, training, and evaluation for UCI Cleveland."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve)

URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
LOCAL = Path(__file__).resolve().parent / 'data' / 'processed.cleveland.data'
FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
NUM = ['age','trestbps','chol','thalach','oldpeak']
CAT = [c for c in FEATURES if c not in NUM]
LABELS = ['Tidak ada penyakit (0)', 'Ada penyakit (1)']
SEED = 42
DESCRIPTIONS = {
'age':'Usia (tahun)', 'sex':'Jenis kelamin pada dataset: 0 perempuan, 1 laki-laki',
'cp':'Tipe nyeri dada: 1 angina tipikal, 2 atipikal, 3 non-angina, 4 asimtomatik',
 'trestbps':'Tekanan darah istirahat (mmHg)', 'chol':'Kolesterol serum (mg/dL)',
'fbs':'Gula darah puasa >120 mg/dL: 0 tidak, 1 ya',
'restecg':'EKG istirahat: 0 normal, 1 abnormalitas ST-T, 2 hipertrofi ventrikel kiri',
 'thalach':'Denyut jantung maksimum (bpm)', 'exang':'Angina akibat latihan: 0 tidak, 1 ya',
 'oldpeak':'Depresi ST akibat latihan relatif terhadap istirahat',
 'slope':'Kemiringan segmen ST puncak latihan: 1 naik, 2 datar, 3 turun',
 'ca':'Jumlah pembuluh utama terlihat pada fluoroskopi (0–3)',
 'thal':'Hasil thallium: 3 normal, 6 fixed defect, 7 reversible defect',
 'num':'Label asli: 0 tidak ada penyakit, 1–4 ada penyakit',
 'target':'Label biner: 0 tidak ada penyakit, 1 ada penyakit'}
CATEGORIES = {'sex':{0:'Perempuan',1:'Laki-laki'},'cp':{1:'Angina tipikal',2:'Angina atipikal',3:'Nyeri non-angina',4:'Asimtomatik'},'fbs':{0:'Tidak',1:'Ya'},'restecg':{0:'Normal',1:'Abnormalitas ST-T',2:'Hipertrofi ventrikel kiri'},'exang':{0:'Tidak',1:'Ya'},'slope':{1:'Naik',2:'Datar',3:'Turun'},'ca':{0:'0',1:'1',2:'2',3:'3'},'thal':{3:'Normal',6:'Fixed defect',7:'Reversible defect'}}

def load_data(source=None):
    source = source if source is not None else (LOCAL if LOCAL.exists() else URL)
    raw = pd.read_csv(source, header=None, na_values=['?'])
    if raw.shape != (303,14):
        raise ValueError(f'Dataset Cleveland harus memiliki 303 baris dan 14 kolom; terbaca {raw.shape}.')
    raw.columns = FEATURES + ['num']
    raw = raw.apply(pd.to_numeric, errors='raise')
    if raw['num'].isna().any() or not raw['num'].isin([0,1,2,3,4]).all():
        raise ValueError('Target asli tidak valid.')
    for col, choices in CATEGORIES.items():
        if not raw[col].dropna().isin(choices).all():
            raise ValueError(f'Kode kategori tidak valid: {col}')
    return raw

def prepare(raw):
    df = raw.drop_duplicates().copy()
    df['target'] = (df['num'] > 0).astype(int)
    return df

def make_pipeline(estimator):
    preprocessing = ColumnTransformer([
        ('numerik', Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]), NUM),
        ('kategori', Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]), CAT)
    ])
    return Pipeline([('preprocessing',preprocessing),('model',estimator)])

def train_models(df):
    X, y = df[FEATURES], df['target']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    estimators = {'SVM': SVC(kernel='rbf', C=1, probability=True, random_state=SEED),
      'Decision Tree': DecisionTreeClassifier(criterion='entropy',max_depth=5,random_state=SEED),
      'Random Forest': RandomForestClassifier(n_estimators=150,random_state=SEED,n_jobs=1),
      'Gaussian Naïve Bayes': GaussianNB()}
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    results, models, rows = {}, {}, []
    for name, estimator in estimators.items():
        model = make_pipeline(estimator)
        scores = cross_val_score(model,X_train,y_train,cv=cv,scoring='f1')
        model.fit(X_train,y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,1]
        row = {'Model':name, 'CV F1 mean':scores.mean(),'CV F1 std':scores.std(),
            'Accuracy':accuracy_score(y_test,pred),'Precision':precision_score(y_test,pred,zero_division=0),
            'Recall':recall_score(y_test,pred,zero_division=0),'F1-score':f1_score(y_test,pred,zero_division=0),'ROC-AUC':roc_auc_score(y_test,prob)}
        fpr,tpr,_ = roc_curve(y_test,prob)
        results[name] = {'matrix':confusion_matrix(y_test,pred,labels=[0,1]),
            'report':pd.DataFrame(classification_report(y_test,pred,labels=[0,1],target_names=LABELS,output_dict=True,zero_division=0)).T,
            'fpr':fpr,'tpr':tpr, 'scores':scores}
        models[name]=model
        rows.append(row)
    metrics = pd.DataFrame(rows).set_index('Model').sort_values('CV F1 mean',ascending=False)
    return {'models':models,'metrics':metrics,'results':results,'best':metrics.index[0], 'train_size':len(X_train),'test_size':len(X_test),'train_counts':y_train.value_counts().sort_index(),'test_counts':y_test.value_counts().sort_index()}
