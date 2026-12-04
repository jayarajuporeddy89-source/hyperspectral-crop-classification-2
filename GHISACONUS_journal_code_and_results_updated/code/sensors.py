import sys,time; sys.path.insert(0,'.')
from common import *
df,bc,wl=load(); rows=[]
SENS={'Sentinel-2 (10 bands)':[490,560,665,705,740,783,842,865,1610,2190],
      'Sentinel-2 VNIR only (8)':[490,560,665,705,740,783,842,865],
      'Landsat-8 OLI (6)':[482,561,655,865,1609,2201]}
def nearest(t): return int(np.argmin(np.abs(wl-t)))
for task in ['Crop type','corn','cotton','soybean','winter_wheat']:
    X,y,d=get_xy(df,bc,task); sp=list(std_cv(len(y)).split(X,y))
    for sn,wls in SENS.items():
        idx=np.unique([nearest(w) for w in wls])
        for mn in ['SVM','RF']:
            a,f=run_cv(models()[mn],X[:,idx],y,sp)
            rows.append(dict(task=task,sensor=sn,bands=len(idx),model=mn,acc=a.mean(),sd=a.std(),f1=f.mean()))
    print(task,flush=True)
out=pd.DataFrame(rows); out.to_csv('results/sensors.csv',index=False)
print(out.pivot_table(index=['task','model'],columns='sensor',values='acc').round(2).to_string())
