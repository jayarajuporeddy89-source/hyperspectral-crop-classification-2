import sys,time; sys.path.insert(0,'.')
from common import *
df,bc,wl=load(); rows=[]
combos={'VIS':['VIS'],'NIR':['NIR'],'SWIR':['SWIR'],'VIS+NIR':['VIS','NIR'],'VIS+SWIR':['VIS','SWIR'],'NIR+SWIR':['NIR','SWIR'],'VIS+NIR+SWIR':['VIS','NIR','SWIR'],'Full':['Full']}
for task in ['Crop type','corn','cotton','soybean','winter_wheat','rice']:
    X,y,d=get_xy(df,bc,task); sp=list(std_cv(len(y)).split(X,y))
    for cn,parts in combos.items():
        idx=np.unique(np.concatenate([region_idx(wl,p) for p in parts]))
        for mn in ['SVM','LR']:
            a,f=run_cv(models()[mn],X[:,idx],y,sp)
            rows.append(dict(task=task,combo=cn,bands=len(idx),model=mn,acc=a.mean(),acc_sd=a.std(),f1=f.mean()))
    print(task,flush=True)
out=pd.DataFrame(rows); out.to_csv('results/combos.csv',index=False)
print(out[out.model=='SVM'].pivot_table(index='task',columns='combo',values='acc').round(2).to_string())
