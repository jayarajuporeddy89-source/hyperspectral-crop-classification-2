import sys,time; sys.path.insert(0,'.')
from common import *
from sklearn.neural_network import MLPClassifier
df,bc,wl=load(); rows=[]; prow=[]
mlp=lambda: make_pipeline(StandardScaler(),MLPClassifier((128,64),alpha=1e-3,early_stopping=True,max_iter=300,random_state=0))
rs=np.random.RandomState(0)
for task in ['Crop type','corn','cotton','soybean','winter_wheat']:
    X,y,d=get_xy(df,bc,task); sp=list(std_cv(len(y)).split(X,y)); t=time.time()
    for inp in ['VIS','NIR','SWIR','Full']:
        a,f=run_cv(mlp(),X[:,region_idx(wl,inp)],y,sp)
        rows.append(dict(task=task,input=inp,model='MLP',acc=a.mean(),sd=a.std(),f1=f.mean()))
    # grouped-permutation importance of each region for the full-spectrum SVM (held-out folds)
    regs={r:region_idx(wl,r) for r in ['VIS','NIR','SWIR']}; drops={r:[] for r in regs}
    for tr,te in sp[:5]:
        m=models()['SVM'].fit(X[tr],y[tr]); base=accuracy_score(y[te],m.predict(X[te]))
        for r,idx in regs.items():
            for _ in range(5):
                Xp=X[te].copy(); perm=rs.permutation(len(te)); Xp[:,idx]=X[te][perm][:,idx]
                drops[r].append(100*(base-accuracy_score(y[te],m.predict(Xp))))
    for r in regs: prow.append(dict(task=task,region=r,bands=len(regs[r]),acc_drop=np.mean(drops[r]),sd=np.std(drops[r])))
    print(task,round(time.time()-t),flush=True)
pd.DataFrame(rows).to_csv('results/mlp.csv',index=False); pd.DataFrame(prow).to_csv('results/perm_region.csv',index=False)
print(pd.DataFrame(rows).pivot_table(index='task',columns='input',values='acc').round(2))
print(pd.DataFrame(prow).pivot_table(index='task',columns='region',values='acc_drop').round(1))
