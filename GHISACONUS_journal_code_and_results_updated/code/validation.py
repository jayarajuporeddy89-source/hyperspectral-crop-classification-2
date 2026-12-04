import sys,time; sys.path.insert(0,'.')
from common import *
from sklearn.model_selection import LeaveOneGroupOut
mods=sys.argv[1].split(','); nrep=int(sys.argv[2])
df,bc,wl=load()
rows=[]
for task in ['Crop type','corn','cotton','soybean','winter_wheat']:
    X,y,d=get_xy(df,bc,task); g=d.Image.values; aez=d.AEZ.values
    k=min(5,len(np.unique(g)))
    # (a) image-grouped CV
    sp=[]
    for r in range(nrep):
        sp+=list(StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=r).split(X,y,g))
    # (b) leave-one-AEZ-out (pooled predictions)
    loao=list(LeaveOneGroupOut().split(X,y,aez)) if len(np.unique(aez))>1 else None
    for inp in ['VIS','NIR','SWIR','Full']:
        idx=region_idx(wl,inp)
        for mn in mods:
            t=time.time()
            a,f=run_cv(models()[mn],X[:,idx],y,sp)
            rows.append(dict(task=task,input=inp,model=mn,scheme='Image-grouped CV',acc=a.mean(),acc_sd=a.std(),f1=f.mean(),n_groups=len(np.unique(g))))
            if loao is not None:
                a2,f2=run_cv(models()[mn],X[:,idx],y,loao)
                rows.append(dict(task=task,input=inp,model=mn,scheme='Leave-one-AEZ-out',acc=a2.mean(),acc_sd=a2.std(),f1=f2.mean(),n_groups=len(np.unique(aez))))
            print(task,inp,mn,'grp %.2f'%a.mean(),('loaez %.2f'%a2.mean()) if loao is not None else '',round(time.time()-t,1),flush=True)
pd.DataFrame(rows).to_csv(f'results/validation_{"-".join(mods)}.csv',index=False)
