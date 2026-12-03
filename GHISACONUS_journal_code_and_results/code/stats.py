import glob,numpy as np,pandas as pd
from scipy import stats
import scikit_posthocs as sp
m=pd.concat([pd.read_csv(f) for f in glob.glob('results/main_*.csv')])
rows=[]
for (task,model),g in m.groupby(['task','model']):
    piv=g.pivot(index='fold',columns='input',values='acc'); n=len(piv)
    reps=5 if n==25 else 1; k=n; ratio=0.25  # n_test/n_train for 5-fold
    best=piv[['VIS','NIR','SWIR']].mean().idxmax(); d=(piv['Full']-piv[best]).values
    var=d.var(ddof=1); t=d.mean()/np.sqrt((1/k+ratio)*var) if var>0 else np.inf
    p=2*stats.t.sf(abs(t),k-1) if np.isfinite(t) else 0.0
    rows.append(dict(task=task,model=model,best_single=best,gain=d.mean(),t=t,p=p,folds=n))
r=pd.DataFrame(rows); 
# Holm correction within the 24 comparisons
o=np.argsort(r.p.values); adj=np.empty(len(r)); mx=0
for i,j in enumerate(o): mx=max(mx,(len(r)-i)*r.p.values[j]); adj[j]=min(1,mx)
r['p_holm']=adj; r.to_csv('results/stats_full_vs_best.csv',index=False)
print(r.round(4).to_string())
# Friedman + Nemenyi across blocks (task x model, excluding rice)
mean=m[m.task!='rice'].groupby(['task','model','input']).acc.mean().unstack()
print(mean.round(1).head(3))
fr=stats.friedmanchisquare(*[mean[c] for c in ['VIS','NIR','SWIR','Full']]); print('Friedman',fr)
ranks=mean.rank(axis=1,ascending=False).mean(); print(ranks)
nem=sp.posthoc_nemenyi_friedman(mean.values); nem.index=nem.columns=mean.columns; print(nem.round(4))
pd.DataFrame({'mean_rank':ranks}).to_csv('results/friedman_ranks.csv'); nem.to_csv('results/nemenyi.csv')
# classifier comparison on full spectrum
sv=m[m.input=='Full'].groupby(['task','model']).acc.mean().unstack(); print(sv.round(2))
