"""Smoke test on synthetic data only; not a report of real model performance."""
import io
import numpy as np
import pandas as pd
from ml import FEATURES, CATEGORIES, NUM, load_data, prepare, train_models

rng = np.random.default_rng(42)
n=303
frame=pd.DataFrame({col:rng.choice(list(CATEGORIES[col]),n) if col in CATEGORIES else rng.integers(1,100,n).astype(float) for col in FEATURES})
frame['num']=rng.choice([0,1,2,3,4],n,p=[.54,.2,.1,.1,.06])
frame.loc[0,'ca']=np.nan
frame.loc[1,'thal']=np.nan
raw=load_data(io.StringIO(frame.to_csv(index=False,header=False,na_rep='?')))
assert raw.shape==(303,14) and raw.isna().sum().sum()==2
df=prepare(raw)
assert df.target.isin([0,1]).all()
bundle=train_models(df)
assert len(bundle['models'])==4
assert bundle['train_size']+bundle['test_size']==len(df)
assert bundle['metrics'].notna().all().all()
for name,model in bundle['models'].items():
    X=df[FEATURES].iloc[:3]
    assert model.predict(X).shape==(3,)
    assert model.predict_proba(X).shape==(3,2)
    assert bundle['results'][name]['matrix'].sum()==bundle['test_size']
print('PASS: synthetic data loader, four models, metrics, and inference. Not actual UCI results.')
