import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src')
from nvlib_n import *
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
b,tb=load_split(R,'train'); F=build_features(b,tb); F=F.join(partB_features(b,tb,F.index))
AE=('SAESOC_','CTCSOC_','MHSOC_','CMATC_')
core=[c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n','lastday')) and c not in ('SAECOUNT','CTCCOUNT','MHCOUNT','CMCOUNT','pm_n','rad_n','sur_n')]
C0=[c for c in core if not c.startswith(LONG_PREF)]+B_VALUE+B_LEVEL
C0=[c for c in C0 if not c.startswith(('B_qtc_','B_hr_')) and c not in ('AEACNRIB',)]
CW=C0+[c for c in F.columns if c.startswith(AE)]+['SAECOUNT','CTCCOUNT','MHCOUNT','CMCOUNT','AEACNRIB']
CW=[c for c in dict.fromkeys(CW) if F[c].astype(float).nunique()>1]
t=b.PROGRESSDAY.values.astype(float); e=b.PROGRESS.values.astype(int); n=len(t)
rk=lambda v: rankdata(v)/len(v)
def oof(cols,seed):
    o=np.zeros(n)
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(n),e):
        Ft,Fv=F.iloc[tr][cols],F.iloc[va][cols]; p=Prep().fit(Ft); pen,sg=prior_penalty(p.names(),0.5,3.0)
        Xt,Xv=p.transform(Ft),p.transform(Fv); m0=0.5*pub_prior_mean(p.names(),p.sd)
        cox=CoxPrior(pen,sg,m0).fit(Xt,t[tr],e[tr]); wb=WeibullPrior(pen,m0).fit(Xt,t[tr],e[tr]); rsf=LogRankForest(300,min_leaf=50,seed=0).fit(Xt,t[tr],e[tr])
        gb=lgb.train(dict(objective=lgb_cox_obj(t[tr],e[tr]),learning_rate=0.02,num_leaves=5,min_data_in_leaf=40,feature_fraction=0.5,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10.0,verbose=-1,seed=0,num_threads=4),lgb.Dataset(Ft.values),num_boost_round=250)
        o[va]=rk(cox.predict(Xv))+rk(wb.predict(Xv))+rk(gb.predict(Fv.values,raw_score=True))+rk(rsf.predict(Xv))
    return o
print('n cols',len(C0),len(CW),flush=True)
for s in (100,):
    a=oof(C0,s); w=oof(CW,s); print(s,'core',round(cindex(t,e,a),4),'wide',round(cindex(t,e,w),4),'d',round(cindex(t,e,w)-cindex(t,e,a),4),flush=True)
