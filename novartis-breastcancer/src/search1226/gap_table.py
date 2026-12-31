import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src'); sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src/search1226')
import numpy as np, pandas as pd, nvlib_n as L
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from cox1 import coxfit
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK='/tmp/claude-0/s/189823155264/scratchpad/tasks'
base,tabs=L.load_split(R,'train'); F=L.build_features(base,tabs)
b=pd.read_csv(f'{R}/train.csv'); ec=pd.read_csv(f'{R}/train/ECOG.csv'); pm=pd.read_csv(f'{R}/train/PriorMED.csv')
assert (b.USUBJID.values==base.USUBJID.values).all()
t=b.PROGRESSDAY.values.astype(float); e=b.PROGRESS.values; n=len(t)
eb=ec[ec.ECOGDAY<=14].sort_values('ECOGDAY').groupby('USUBJID').ECOG.last()
F['ecog_base']=b.USUBJID.map(eb).values
F['B2']=b.USUBJID.isin(set(pm[pm.PTMEDSET==3].USUBJID)).values.astype(float)
F['pre']=(b.MENOSTAT==1).values.astype(float)
zN=np.load(f'{TK}/nv-coxN2/ref_oof.npz'); G=np.load(f'{TK}/nv-agent/g.npz')
Ss=[]; slopes=[]
for s in (100,101,102):
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e)); gr=np.empty(n)
    for _,va in f: gr[va]=rankdata(G[f'real_{s}'][va])/len(va)
    S=zN[f'0_{s}']+2*gr; Ss.append(S); slopes.append(coxfit(S[:,None],t,e)[0][0])
pub=dict(L.PUB_LOGHR); pub.update({'ecog_base':0.30,'B2':0.50,'pre':0.03})
src={'ecog_base':'PUB_LOGHR B_ecog (L08) / CompLEEment ECOG2 0.33','B2':'RIBECCA CT.gov','pre':'RIBECCA CT.gov'}
rows=[]
for k in ['AGEGROUP','META','HISTGRAD','n_metsites','denovo','yrs_since_dx','dfi_yrs','THERAPY4','THERAPY1','pm_prog','pm_bestPD','pm_nclass','sur_resid','rad_brain','ecog_base','B2','pre']:
    x=F[k].astype(float).values; m=~np.isnan(x)
    if m.sum()<50 or np.nanstd(x)==0: continue
    raw,rse=coxfit(x[m][:,None],t[m],e[m])
    imp=np.mean([sl*np.polyfit(x[m],S[m],1)[0] for sl,S in zip(slopes,Ss)])
    sd=np.nanstd(x)
    rows.append(dict(f=k,n=int(m.sum()),sd=round(sd,3),raw=round(raw[0],3),raw_se=round(rse[0],3),coxN=round(imp,3),pub=pub.get(k),
                     gap_sd=round((pub.get(k,np.nan)-imp)*sd,3) if k in pub else None,raw_gap_sd=round((raw[0]-imp)*sd,3)))
T=pd.DataFrame(rows).sort_values('gap_sd',key=lambda c:-c.abs())
pd.set_option('display.width',200); print(T.to_string(index=False)); print('slopes',np.round(slopes,3))
T.to_csv(sys.argv[1],sep='\t',index=False)
