import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
C={'VIS':'#4C78A8','NIR':'#F58518','SWIR':'#54A24B','Full':'#B279A2'}
inp=['VIS','NIR','SWIR','Full']
# Fig 1 validation
v=pd.read_csv('results/validation_SVM-LR.csv'); v=v[v.model=='SVM']
main=pd.concat([pd.read_csv(f'results/main_Crop type_SVM-LR.csv')]); mm=main[main.model=='SVM'].groupby('input').acc.mean()
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
w=0.26
for j,(sch,lab) in enumerate([('Random',None),('Image-grouped CV',None),('Leave-one-AEZ-out',None)]):
    vals=[mm[i] if sch=='Random' else v[(v.task=='Crop type')&(v.scheme==sch)&(v.input==i)].acc.iloc[0] for i in inp]
    ax[0].bar(np.arange(4)+(j-1)*w,vals,w,label=['Random pixel CV','Image-grouped CV','Leave-one-AEZ-out'][j],color=['#999999','#4C78A8','#E45756'][j])
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(inp); ax[0].set_ylabel('SVM accuracy (%)'); ax[0].set_title('(a) Crop type',loc='left'); ax[0].legend(frameon=False,fontsize=7,loc='upper left'); ax[0].set_ylim(0,100)
tasks=['corn','cotton','soybean','winter_wheat']; x=np.arange(len(tasks))
for j,(sch,col) in enumerate([('Random','#999999'),('Image-grouped CV','#4C78A8'),('Leave-one-AEZ-out','#E45756')]):
    vals=[]
    for t in tasks:
        if sch=='Random':
            d=pd.read_csv(f'results/main_{t}_SVM-LR-RF-XGB.csv'); vals.append(d[(d.model=='SVM')&(d.input=='Full')].acc.mean())
        else: vals.append(v[(v.task==t)&(v.scheme==sch)&(v.input=='Full')].acc.iloc[0])
    ax[1].bar(x+(j-1)*w,vals,w,color=col)
ax[1].set_xticks(x); ax[1].set_xticklabels(['Corn','Cotton','Soybean','Winter\nwheat']); ax[1].set_title('(b) Stage, full spectrum',loc='left'); ax[1].set_ylim(0,100)
plt.tight_layout(); plt.savefig('figs/fig_validation.png',dpi=220); plt.close()
# Fig 2 size control
s=pd.read_csv('results/sizecontrol.csv'); fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
t='Crop type'; g=s[s.task==t]
for k,(rn,sz) in enumerate([('VIS',27),('NIR',34),('SWIR',66)]):
    r=g[(g.kind=='random')&(g['size']==sz)].acc
    ax[0].boxplot(r,positions=[k],widths=0.45,showfliers=False,medianprops=dict(color='k'))
    ax[0].scatter([k],[g[(g.kind=='region')&(g.label==rn)].acc.iloc[0]],color=C[rn],zorder=3,s=45,marker='D')
ax[0].axhline(87.16,color=C['Full'],ls='--',lw=1); ax[0].text(2.45,87.5,'Full (131)',ha='right',color=C['Full'],fontsize=7)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['27 bands\n(VIS size)','34 bands\n(NIR size)','66 bands\n(SWIR size)']); ax[0].set_ylabel('SVM accuracy (%)'); ax[0].set_title('(a) Region (diamond) vs random subsets',loc='left',fontsize=8)
w27=g[g.kind=='window27']
ax[1].plot(w27.center,w27.acc,'o-',color='#444',ms=3); ax[1].axhline(87.16,color=C['Full'],ls='--',lw=1)
for a,b,c in [(470,750,'VIS'),(750,1200,'NIR'),(1200,2345,'SWIR')]: ax[1].axvspan(a,b,color=C[c],alpha=0.12)
ax[1].set_xlabel('Window centre (nm)'); ax[1].set_title('(b) Sliding 27-band windows',loc='left',fontsize=8)
plt.tight_layout(); plt.savefig('figs/fig_sizecontrol.png',dpi=220); plt.close()
# Fig 3 band selection
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0)); cols={'ANOVA-F':'#999','MI':'#bbb','RF-importance':'#F58518','Cluster-F':'#B279A2','Uniform':'#4C78A8'}
for a,(t,full,tl) in zip(ax,[('Crop type',87.16,'(a) Crop type'),('winter_wheat',92.98,'(b) Winter wheat stage')]):
    b=pd.read_csv(f'results/bandsel_{t}.csv')
    for m,c in cols.items():
        d=b[b.method==m]; a.plot(d.k,d.acc,'o-',ms=3,label=m,color=c,ls='--' if m in ['ANOVA-F','MI'] else '-')
    a.axhline(full,color='k',lw=0.8,ls=':'); a.set_xlabel('Number of selected bands'); a.set_title(tl,loc='left')
ax[0].set_ylabel('SVM accuracy (%)'); ax[0].legend(frameon=False,fontsize=6.5)
plt.tight_layout(); plt.savefig('figs/fig_bandsel.png',dpi=220); plt.close()
# Fig 4 season confound
sc=pd.read_csv('results/season_confound.csv'); fig,ax=plt.subplots(figsize=(4.6,2.9))
tk=['corn','cotton','soybean','winter_wheat']; x=np.arange(4)
sv=[pd.read_csv(f'results/main_{t}_SVM-LR-RF-XGB.csv').query("model=='SVM' and input=='Full'").acc.mean() for t in tk]
ax.bar(x-0.2,sv,0.4,color=C['Full'],label='Spectral SVM (full)'); ax.bar(x+0.2,[sc[(sc.task==t)&(sc.predictor=='Month+JD')].acc.iloc[0] for t in tk],0.4,color='#E45756',label='Month + Julian day only')
ax.set_xticks(x); ax.set_xticklabels(['Corn','Cotton','Soybean','Winter\nwheat']); ax.set_ylim(50,102); ax.set_ylabel('Stage accuracy (%)'); ax.legend(frameon=False,fontsize=7,loc='lower right')
plt.tight_layout(); plt.savefig('figs/fig_season.png',dpi=220); plt.close()
# Fig 5 combos
cb=pd.read_csv('results/combos.csv'); cb=cb[(cb.model=='SVM')]
order=['VIS','NIR','SWIR','VIS+NIR','VIS+SWIR','NIR+SWIR','VIS+NIR+SWIR','Full']
p=cb.pivot_table(index='task',columns='combo',values='acc')[order].loc[['Crop type','corn','cotton','soybean','winter_wheat']]
fig,ax=plt.subplots(figsize=(7.2,3.0)); x=np.arange(len(p)); w=0.1
cm=plt.cm.viridis(np.linspace(0.05,0.95,8))
for j,c in enumerate(order): ax.bar(x+(j-3.5)*w,p[c],w,label=c,color=cm[j])
ax.set_xticks(x); ax.set_xticklabels(['Crop type','Corn','Cotton','Soybean','Winter wheat']); ax.set_ylim(60,100); ax.set_ylabel('SVM accuracy (%)'); ax.legend(frameon=False,fontsize=6.5,ncol=4,loc='upper center',bbox_to_anchor=(0.5,1.2))
plt.tight_layout(); plt.savefig('figs/fig_combos.png',dpi=220); plt.close()
# Fig 6 confusion
cm=np.load('results/cm_SVM.npy'); n=cm/cm.sum(1,keepdims=True); lab=['Corn','Cotton','Rice','Soybean','W. wheat']
fig,ax=plt.subplots(figsize=(3.6,3.2)); im=ax.imshow(n,cmap='Blues',vmin=0,vmax=1)
for i in range(5):
    for j in range(5): ax.text(j,i,f'{100*n[i,j]:.0f}',ha='center',va='center',color='white' if n[i,j]>0.5 else 'black',fontsize=8)
ax.set_xticks(range(5)); ax.set_xticklabels(lab,rotation=35,ha='right'); ax.set_yticks(range(5)); ax.set_yticklabels(lab); ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout(); plt.savefig('figs/fig_confusion.png',dpi=220); plt.close()
print('ok')
