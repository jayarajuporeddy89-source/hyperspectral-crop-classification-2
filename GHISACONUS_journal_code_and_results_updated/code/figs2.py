import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Serif','font.size':9,'axes.linewidth':0.6,'axes.spines.top':False,'axes.spines.right':False,
 'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8,'axes.labelsize':9,'mathtext.fontset':'stix'})
GR={'rand':'#9a9a9a','grp':'#3b5b8c','loa':'#b2432f'}
inp=['VIS','NIR','SWIR','Full']; COL={'VIS':'#3b5b8c','NIR':'#c07a22','SWIR':'#4f8a55','Full':'#6b4a7a'}
def panel(ax,s): ax.text(-0.02,1.06,s,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom')
v=pd.read_csv('results/validation_SVM-LR.csv'); v=v[v.model=='SVM']
mm={t:pd.concat([pd.read_csv(f'results/main_{t}_SVM-LR-RF-XGB.csv')]) if t!='Crop type' else pd.read_csv('results/main_Crop type_SVM-LR.csv') for t in ['Crop type','corn','cotton','soybean','winter_wheat']}
def rnd(t,i): d=mm[t]; d=d[(d.model=='SVM')&(d.input==i)]; return d.acc.mean(),d.acc.std(ddof=0)
# Fig1
fig,ax=plt.subplots(1,2,figsize=(7.0,2.9),gridspec_kw={'width_ratios':[1,1.15]}); w=0.26
for j,(sch,lab,c) in enumerate([('Random','Random pixel CV',GR['rand']),('Image-grouped CV','Image-grouped CV',GR['grp']),('Leave-one-AEZ-out','Leave-one-AEZ-out',GR['loa'])]):
    vals=[rnd('Crop type',i)[0] if sch=='Random' else v[(v.task=='Crop type')&(v.scheme==sch)&(v.input==i)].acc.iloc[0] for i in inp]
    errs=[rnd('Crop type',i)[1] if sch=='Random' else v[(v.task=='Crop type')&(v.scheme==sch)&(v.input==i)].acc_sd.iloc[0] for i in inp]
    ax[0].bar(np.arange(4)+(j-1)*w,vals,w,yerr=errs,error_kw=dict(lw=0.6,capsize=1.5),label=lab,color=c)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(inp); ax[0].set_ylabel('SVM accuracy (%)'); ax[0].set_ylim(0,100); ax[0].legend(frameon=False,loc='upper right',fontsize=7.2); panel(ax[0],'(a)'); ax[0].set_xlabel('Crop type, spectral input')
tk=['corn','cotton','soybean','winter_wheat']; x=np.arange(4)
for j,(sch,c) in enumerate([('Random',GR['rand']),('Image-grouped CV',GR['grp']),('Leave-one-AEZ-out',GR['loa'])]):
    vals=[rnd(t,'Full')[0] if sch=='Random' else v[(v.task==t)&(v.scheme==sch)&(v.input=='Full')].acc.iloc[0] for t in tk]
    errs=[rnd(t,'Full')[1] if sch=='Random' else v[(v.task==t)&(v.scheme==sch)&(v.input=='Full')].acc_sd.iloc[0] for t in tk]
    ax[1].bar(x+(j-1)*w,vals,w,yerr=errs,error_kw=dict(lw=0.6,capsize=1.5),color=c)
ax[1].set_xticks(x); ax[1].set_xticklabels(['Corn','Cotton','Soybean','Winter wheat']); ax[1].set_ylim(0,100); panel(ax[1],'(b)'); ax[1].set_xlabel('Growth-stage task, full spectrum')
plt.tight_layout(w_pad=1.5); plt.savefig('figs/fig_validation.png',dpi=300); plt.close()
# Fig2 size control
s=pd.read_csv('results/sizecontrol.csv'); g=s[s.task=='Crop type']; fig,ax=plt.subplots(1,2,figsize=(7.0,2.8),gridspec_kw={'width_ratios':[1,1.2]})
for k,(rn,sz) in enumerate([('VIS',27),('NIR',34),('SWIR',66)]):
    r=g[(g.kind=='random')&(g['size']==sz)].acc
    ax[0].boxplot(r,positions=[k],widths=0.42,showfliers=False,medianprops=dict(color='k',lw=1),boxprops=dict(lw=0.7),whiskerprops=dict(lw=0.7),capprops=dict(lw=0.7))
    ax[0].scatter([k],[g[(g.kind=='region')&(g.label==rn)].acc.iloc[0]],color=COL[rn],zorder=3,s=36,marker='D',edgecolor='k',lw=0.4)
ax[0].axhline(87.16,color=COL['Full'],ls='--',lw=0.9); ax[0].text(2.45,87.4,'full spectrum (131 bands)',ha='right',color=COL['Full'],fontsize=7.5)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['27 bands','34 bands','66 bands']); ax[0].set_ylabel('SVM accuracy (%)'); ax[0].set_ylim(68,89.5); panel(ax[0],'(a)')
ax[0].scatter([],[],marker='D',color='#888',edgecolor='k',lw=0.4,s=30,label='Contiguous region'); ax[0].plot([],[],color='k',lw=1,label='Random subsets (n = 12)'); ax[0].legend(frameon=False,loc='lower right',fontsize=7.2)
w27=g[g.kind=='window27']
for a,b,c in [(470,750,'VIS'),(750,1200,'NIR'),(1200,2345,'SWIR')]: ax[1].axvspan(a,b,color=COL[c],alpha=0.10,lw=0); ax[1].text((a+b)/2,60.8,c,ha='center',fontsize=8,color=COL[c])
ax[1].plot(w27.center,w27.acc,'-o',color='#333',ms=3,lw=0.9); ax[1].axhline(87.16,color=COL['Full'],ls='--',lw=0.9)
ax[1].set_xlabel('Window centre (nm)'); ax[1].set_ylabel('SVM accuracy (%)'); ax[1].set_ylim(60,89.5); panel(ax[1],'(b)')
plt.tight_layout(w_pad=1.5); plt.savefig('figs/fig_sizecontrol.png',dpi=300); plt.close()
# Fig3 band selection
fig,ax=plt.subplots(1,2,figsize=(7.0,2.8)); st={'ANOVA-F':('#8c8c8c','--','s'),'MI':('#b5b5b5','--','^'),'RF-importance':('#c07a22','-','v'),'Cluster-F':('#6b4a7a','-','o'),'Uniform':('#3b5b8c','-','D')}
for a,(t,full,l) in zip(ax,[('Crop type',87.16,'(a)'),('winter_wheat',92.98,'(b)')]):
    b=pd.read_csv(f'results/bandsel_{t}.csv')
    for m_,(c,ls,mk) in st.items():
        d=b[b.method==m_]; a.plot(d.k,d.acc,ls=ls,marker=mk,ms=3.2,lw=1,color=c,label=m_.replace('RF-importance','RF importance').replace('MI','Mutual info.').replace('Cluster-F','Cluster + F-score'))
    a.axhline(full,color='k',lw=0.7,ls=':'); a.text(a.get_xlim()[0]+0.8,full+0.35,'all 131 bands',ha='left',fontsize=7.5); a.set_xlabel('Number of selected bands'); panel(a,l)
ax[0].set_ylabel('SVM accuracy (%)'); ax[0].legend(frameon=False,loc='lower right',fontsize=7.2)
plt.tight_layout(w_pad=1.5); plt.savefig('figs/fig_bandsel.png',dpi=300); plt.close()
# Fig4 season
sc=pd.read_csv('results/season_confound.csv'); fig,ax=plt.subplots(figsize=(4.4,2.7)); tk=['corn','cotton','soybean','winter_wheat']; x=np.arange(4)
ax.bar(x-0.19,[rnd(t,'Full')[0] for t in tk],0.36,color=COL['Full'],label='Spectral SVM (131 bands)'); ax.bar(x+0.19,[sc[(sc.task==t)&(sc.predictor=='Month+JD')].acc.iloc[0] for t in tk],0.36,color='#b2432f',label='Month and Julian day only')
ax.set_xticks(x); ax.set_xticklabels(['Corn','Cotton','Soybean','Winter wheat']); ax.set_ylim(60,104); ax.set_ylabel('Stage accuracy (%)'); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=7.5,ncol=2,columnspacing=1.0,handlelength=1.2)
plt.tight_layout(); plt.savefig('figs/fig_season.png',dpi=300); plt.close()
# Fig5 combos
cb=pd.read_csv('results/combos.csv'); cb=cb[cb.model=='SVM']; order=['VIS','NIR','SWIR','VIS+NIR','VIS+SWIR','NIR+SWIR','VIS+NIR+SWIR','Full']
p=cb.pivot_table(index='task',columns='combo',values='acc')[order].loc[['Crop type','corn','cotton','soybean','winter_wheat']]
fig,ax=plt.subplots(figsize=(7.0,2.7)); x=np.arange(len(p)); w=0.105; cm=['#3b5b8c','#c07a22','#4f8a55','#8aa4c8','#8fc29a','#e0b46b','#b7a3c4','#4a3258']
for j,c in enumerate(order): ax.bar(x+(j-3.5)*w,p[c],w,label=c,color=cm[j],edgecolor='white',lw=0.3)
ax.set_xticks(x); ax.set_xticklabels(['Crop type','Corn','Cotton','Soybean','Winter wheat']); ax.set_ylim(60,100); ax.set_ylabel('SVM accuracy (%)'); ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(0.5,1.22),fontsize=7.3,columnspacing=1.2,handlelength=1.2)
plt.tight_layout(); plt.savefig('figs/fig_combos.png',dpi=300); plt.close()
# Fig6 confusion
cmx=np.load('results/cm_SVM.npy'); n=cmx/cmx.sum(1,keepdims=True); lab=['Corn','Cotton','Rice','Soybean','W. wheat']
fig,ax=plt.subplots(figsize=(3.3,3.0)); im=ax.imshow(n,cmap='Greys',vmin=0,vmax=1)
for i in range(5):
    for j in range(5): ax.text(j,i,f'{100*n[i,j]:.1f}',ha='center',va='center',color='white' if n[i,j]>0.55 else 'black',fontsize=7.5)
ax.set_xticks(range(5)); ax.set_xticklabels(lab,rotation=30,ha='right'); ax.set_yticks(range(5)); ax.set_yticklabels(lab); ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.6)
plt.tight_layout(); plt.savefig('figs/fig_confusion.png',dpi=300); plt.close()
print('ok')
