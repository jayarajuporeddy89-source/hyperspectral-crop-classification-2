import re, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
DATA='/mnt/user-data/uploads/GHISACONUS_2008_001_speclib.csv'
SEED=0
def load():
    df=pd.read_csv(DATA)
    bc=[c for c in df.columns if re.fullmatch(r'X\d+',c)]
    wl=np.array([int(c[1:]) for c in bc])
    return df,bc,wl
REG={'VIS':(470,750),'NIR':(750,1200),'SWIR':(1200,2345)}
def region_idx(wl,name):
    if name=='Full': return np.arange(len(wl))
    lo,hi=REG[name]
    # same convention as the original split files: lo <= wl < hi for VIS/NIR, SWIR inclusive
    return np.where((wl>=lo)&(wl<=hi))[0]
def models():
    return {'SVM':make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')),
            'RF':RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=-1),
            'LR':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)),
            'XGB':XGBClassifier(n_estimators=200,max_depth=4,learning_rate=0.1,subsample=0.9,colsample_bytree=0.9,eval_metric='mlogloss',random_state=SEED,n_jobs=-1,verbosity=0)}
def tasks(df):
    t={'Crop type':(np.ones(len(df),bool),'Crop')}
    for c in ['corn','cotton','rice','soybean','winter_wheat']:
        t[c]=(df.Crop.values==c,'Stage')
    return t

from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.base import clone
def get_xy(df,bc,task):
    mask,target=tasks(df)[task]
    d=df[mask]
    X=d[bc].values.astype(float); y=LabelEncoder().fit_transform(d[target]); return X,y,d
def std_cv(n):
    return RepeatedStratifiedKFold(n_splits=5,n_repeats=(5 if n<=1500 else 1),random_state=SEED)
def run_cv(model,X,y,splits):
    acc=[];f1=[]
    for tr,te in splits:
        m=clone(model).fit(X[tr],y[tr]); p=m.predict(X[te])
        acc.append(100*accuracy_score(y[te],p)); f1.append(100*f1_score(y[te],p,average='macro'))
    return np.array(acc),np.array(f1)
