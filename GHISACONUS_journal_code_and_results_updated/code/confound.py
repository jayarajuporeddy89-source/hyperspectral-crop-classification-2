import sys; sys.path.insert(0,'.')
from common import *
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
df,bc,wl=load(); rows=[]
for task in ['corn','cotton','soybean','winter_wheat','rice']:
    X,y,d=get_xy(df,bc,task)
    sp=list(std_cv(len(y)).split(X,y))
    for name,F in [('Month only',d[['Month']].values),('Month+JD',d[['Month','jd']].values)]:
        a,f=run_cv(DecisionTreeClassifier(random_state=0),F,y,sp)
        rows.append(dict(task=task,predictor=name,acc=a.mean(),f1=f.mean()))
    a,f=run_cv(DummyClassifier(strategy='most_frequent'),X,y,sp); rows.append(dict(task=task,predictor='Majority class',acc=a.mean(),f1=f.mean()))
    # how many (Image) groups per stage / is stage constant within image?
    g=d.groupby('Image').Stage.nunique(); rows.append(dict(task=task,predictor='frac. scenes with a single stage',acc=100*(g==1).mean(),f1=np.nan))
out=pd.DataFrame(rows); out.to_csv('results/season_confound.csv',index=False); print(out.round(1).to_string())
# per-class report + confusion for crop type (SVM full, std CV) and balanced-class-weight variant
X,y,d=get_xy(df,bc,'Crop type'); classes=sorted(d.Crop.unique())
cv=StratifiedKFold(5,shuffle=True,random_state=0)
for name,m in [('SVM',models()['SVM']),('SVM balanced',make_pipeline(StandardScaler(),SVC(C=10,gamma='scale',class_weight='balanced')))]:
    p=cross_val_predict(m,X,y,cv=cv)
    print(name,'acc %.2f macroF1 %.2f'%(100*accuracy_score(y,p),100*f1_score(y,p,average='macro')))
    print(classification_report(y,p,target_names=classes,digits=3))
    np.save(f'results/cm_{name.replace(" ","_")}.npy',confusion_matrix(y,p))
