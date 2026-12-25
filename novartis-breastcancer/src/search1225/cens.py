# Q: does Harrell's C reward ranking likely-censored patients low? censoring-hazard model blended into coxN2 (obs only)
import sys; sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, nvlib_n2 as L, warnings; warnings.filterwarnings('ignore')
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from nvlib import cindex
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; W='/tmp/claude-0/s/189823155264/scratchpad/tasks/nv-coxN3'
base,tabs=L.load_split(R,'train'); t=base.PROGRESSDAY.values.astype(float); e=base.PROGRESS.values.astype(int); n=len(t)
F=L.build_features(base,tabs); F=F.select_dtypes('number')
print('features',F.shape)
Z=np.load(W+'/ref_n2_oof_100.npz'); G=np.load('/tmp/claude-0/s/189823155264/scratchpad/tasks/nv-agent/g.npz')
rk=lambda v: rankdata(v)/len(v)
out={}
for s in (100,101,102):
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e)); g=np.empty(n); cz=np.empty(n); lg=np.empty(n); hz=np.empty(n)
    for tr,va in f:
        g[va]=rk(G[f'real_{s}'][va])
        p=L.Prep().fit(F.iloc[tr]); Xtr=p.transform(F.iloc[tr]); Xva=p.transform(F.iloc[va])
        m=L.CoxL2(0.5).fit(Xtr,t[tr],1-e[tr]); cz[va]=rk(m.predict(Xva))
        m2=L.CoxL2(0.5).fit(Xtr,t[tr],e[tr]); hz[va]=rk(m2.predict(Xva))
        lr=LogisticRegression(C=0.01,max_iter=2000).fit(Xtr,e[tr]); lg[va]=rk(lr.predict_proba(Xva)[:,1])
    base_r=Z[f'0_{s}']+2*g
    row={'ref':cindex(t,e,base_r),'cens_model_C_on_cens':cindex(t,1-e,cz),'cens_as_risk':cindex(t,e,-cz),'hz_all':cindex(t,e,hz),'logit_E':cindex(t,e,lg),'rho(ref,cens)':spearmanr(base_r,cz)[0]}
    for w in (0.5,1,2,4):
        row[f'ref-{w}cens']=cindex(t,e,base_r-w*cz); row[f'ref+{w}logit']=cindex(t,e,base_r+w*lg)
    out[s]=row; print(s,{k:round(v,4) for k,v in row.items()},flush=True)
