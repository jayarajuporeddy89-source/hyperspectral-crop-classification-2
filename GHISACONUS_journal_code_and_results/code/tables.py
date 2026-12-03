import glob,json,pandas as pd,numpy as np
m=pd.concat([pd.read_csv(f) for f in glob.glob('results/main_*.csv')])
orig=pd.read_csv('/mnt/user-data/uploads/results.csv')
nm={'all_crops':'Crop type','winter_wheat':'winter_wheat'}
rng={'470-750':'VIS','750-1200':'NIR','1200-2345':'SWIR','full-spectrum':'Full'}; mo={'SVM (RBF)':'SVM','Random Forest':'RF','Logistic Regression':'LR','XGBoost':'XGB'}
orig['task']=orig.crop.replace(nm); orig['input']=orig.range.map(rng); orig['model']=orig.model.map(mo)
a=m.groupby(['task','input','model']).acc.mean().reset_index().merge(orig[['task','input','model','accuracy_mean']],on=['task','input','model'])
a['d']=(a.acc-a.accuracy_mean).abs(); print('max dev',a.d.max().round(3),'mean dev',a.d.mean().round(3)); print(a.sort_values('d').tail(3))
T={}
g=m.groupby(['task','input','model']).acc.agg(['mean',lambda s: np.std(s.values)]).reset_index(); g.columns=['task','input','model','mean','std']
T['main']={f"{r.task}|{r.input}|{r.model}":[round(r['mean'],2),round(r['std'],2)] for _,r in g.iterrows()}
T['f1']={f"{r.task}|{r.input}|{r.model}":round(r.f1,2) for _,r in m.groupby(['task','input','model']).f1.mean().reset_index().iterrows()}
v=pd.read_csv('results/validation_SVM-LR.csv'); T['val']={f"{r.task}|{r.scheme}|{r.input}|{r.model}":[round(r.acc,2),round(r.acc_sd,2)] for _,r in v.iterrows()}
T['season']=pd.read_csv('results/season_confound.csv').round(2).to_dict('records')
c=pd.read_csv('results/combos.csv'); T['combos']={f"{r.task}|{r.combo}|{r.model}":[round(r.acc,2),r.bands] for _,r in c.iterrows()}
b=pd.concat([pd.read_csv(f'results/bandsel_{t}.csv') for t in ['Crop type','corn','cotton','soybean','winter_wheat']]); T['bandsel']={f"{r.task}|{r.method}|{r.k}":round(r.acc,2) for _,r in b.iterrows()}
s=pd.read_csv('results/sensors.csv'); T['sens']={f"{r.task}|{r.sensor}|{r.model}":round(r.acc,2) for _,r in s.iterrows()}
T['stats']=pd.read_csv('results/stats_full_vs_best.csv').round(4).to_dict('records')
T['mlp']={f"{r.task}|{r.input}":round(r.acc,2) for _,r in pd.read_csv('results/mlp.csv').iterrows()}
T['perm']=pd.read_csv('results/perm_region.csv').round(1).to_dict('records')
sz=pd.read_csv('results/sizecontrol.csv'); r=sz[sz.kind=='random'].groupby(['task','size']).acc.agg(['mean','std']).reset_index(); T['rand']={f"{x.task}|{x['size']}":[round(x['mean'],2),round(x['std'],2)] for _,x in r.iterrows()}
json.dump(T,open('tables.json','w'))
print(T['perm'][:3]); 
for t in ['corn','cotton','soybean','winter_wheat']:
    print(t,[T['bandsel'][f'{t}|Cluster-F|{k}'] for k in [10,20,30]],T['main'][f'{t}|Full|SVM'])
