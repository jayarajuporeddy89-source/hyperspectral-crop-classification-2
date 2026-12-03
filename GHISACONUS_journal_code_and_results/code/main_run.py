import sys,time; sys.path.insert(0,'.')
from common import *
task=sys.argv[1]; mods=sys.argv[2].split(',')
df,bc,wl=load(); X,y,d=get_xy(df,bc,task)
splits=list(std_cv(len(y)).split(X,y))
rows=[]
for inp in ['VIS','NIR','SWIR','Full']:
    idx=region_idx(wl,inp)
    for mn in mods:
        t=time.time()
        a,f=run_cv(models()[mn],X[:,idx],y,splits)
        for k,(ai,fi) in enumerate(zip(a,f)): rows.append(dict(task=task,input=inp,model=mn,fold=k,acc=ai,f1=fi))
        print(task,inp,mn,round(a.mean(),2),round(a.std(),2),round(time.time()-t,1),flush=True)
pd.DataFrame(rows).to_csv(f'results/main_{task}_{"-".join(mods)}.csv',index=False)
