import sys,time; sys.path.insert(0,'.')
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from common import *
from sklearn.feature_selection import f_classif, mutual_info_classif
task=sys.argv[1]; ks=[int(k) for k in sys.argv[2].split(',')]
df,bc,wl=load(); X,y,d=get_xy(df,bc,task); sp=list(std_cv(len(y)).split(X,y))
def rank(method,Xtr,ytr):
    if method=='ANOVA-F': s=np.nan_to_num(f_classif(Xtr,ytr)[0])
    elif method=='MI': s=mutual_info_classif(Xtr,ytr,random_state=0)
    else: s=RandomForestClassifier(100,random_state=0,n_jobs=-1).fit(Xtr,ytr).feature_importances_
    return np.argsort(-s)
METHODS=['ANOVA-F','MI','RF-importance','Cluster-F','Uniform']
def cluster_select(Xtr,ytr,k):
    C=np.corrcoef(Xtr.T); D=1-np.abs(C); np.fill_diagonal(D,0)
    Z=linkage(squareform(D,checks=False),'average'); lab=fcluster(Z,k,'maxclust')
    F=np.nan_to_num(f_classif(Xtr,ytr)[0]); idx=[]
    for c in np.unique(lab):
        m=np.where(lab==c)[0]; idx.append(m[np.argmax(F[m])])
    return np.array(idx)
rows=[];sel=[]; t=time.time()
res={(m,k):[] for m in METHODS for k in ks}
for fi,(tr,te) in enumerate(sp):
    orders={m:rank(m,X[tr],y[tr]) for m in ['ANOVA-F','MI','RF-importance']}
    for m in METHODS:
        for k in ks:
            if m=='Cluster-F': idx=cluster_select(X[tr],y[tr],k)
            elif m=='Uniform': idx=np.unique(np.round(np.linspace(0,len(wl)-1,k)).astype(int))
            else: idx=orders[m][:k]
            mod=clone(models()['SVM']).fit(X[tr][:,idx],y[tr])
            res[(m,k)].append(100*accuracy_score(y[te],mod.predict(X[te][:,idx])))
            if k==10: sel.append(dict(task=task,method=m,fold=fi,bands=';'.join(map(str,wl[idx]))))
for (m,k),v in res.items(): rows.append(dict(task=task,method=m,k=k,acc=np.mean(v),acc_sd=np.std(v)))
out=pd.DataFrame(rows); out.to_csv(f'results/bandsel_{task}.csv',index=False); pd.DataFrame(sel).to_csv(f'results/bandsel_sel_{task}.csv',index=False)
print(task,round(time.time()-t)); print(out.pivot_table(index='k',columns='method',values='acc').round(2))
