import sys,time; sys.path.insert(0,'.')
from common import *
df,bc,wl=load(); rng=np.random.RandomState(0); rows=[]
sizes={'VIS':27,'NIR':34,'SWIR':66}
for task in ['Crop type','corn','cotton','soybean','winter_wheat']:
    X,y,d=get_xy(df,bc,task); sp=list(std_cv(len(y)).split(X,y)); t=time.time()
    for rn,sz in sizes.items():
        a,_=run_cv(models()['SVM'],X[:,region_idx(wl,rn)],y,sp)
        rows.append(dict(task=task,kind='region',size=sz,label=rn,acc=a.mean()))
        for r in range(12):
            idx=np.sort(rng.choice(len(wl),sz,replace=False))
            a,_=run_cv(models()['SVM'],X[:,idx],y,sp)
            rows.append(dict(task=task,kind='random',size=sz,label=f'rand{r}',acc=a.mean()))
    # sliding windows (27 bands, stride 6) = size of VIS region
    for s in range(0,len(wl)-27+1,6):
        idx=np.arange(s,s+27); a,_=run_cv(models()['SVM'],X[:,idx],y,sp)
        rows.append(dict(task=task,kind='window27',size=27,label=f'{wl[s]}-{wl[s+26]}',acc=a.mean(),center=wl[s+13]))
    print(task,round(time.time()-t),flush=True)
out=pd.DataFrame(rows); out.to_csv('results/sizecontrol.csv',index=False)
r=out[out.kind=='random'].groupby(['task','size']).acc.agg(['mean','std','max']).round(2); print(r.to_string())
print(out[out.kind=='region'].pivot_table(index='task',columns='label',values='acc').round(2))
