# which pool rows transfer to the competition texts? cheap TF-IDF LinearSVC fit on pool subsets, scored on train.csv (never fit on train)
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack
S=sys.argv[1]; PER=int(sys.argv[2]) if len(sys.argv)>2 else 1500
tr=pd.read_csv(f"{S}/data/ntl/dbt/in/name-that-llm/train.csv"); cls=sorted(tr.model.unique()); K=len(cls)
p=pd.read_parquet(f"{S}/data/ntl/pool_v19/ntl_open_pool.parquet")
p=p[(~p.flag_train_prompt_regen.astype(bool))&(~p.flag_near_train_prompt.astype(bool))&(p.max_cos_train<0.5)&(p.max_sim_train_prompt<0.5)&p.n_words.between(35,300)&p.model.isin(cls)].reset_index(drop=True)
y=np.searchsorted(cls,tr.model.values)
def ba(pr): return float(np.mean([np.mean(pr[y==k]==k) for k in range(K)]))
def samp(sel, wcol=None, seed=1):
    out=[]
    for m,d in p[sel].groupby('model'):
        n=min(PER,len(d)); w=None if wcol is None else np.minimum(d[wcol].values,np.quantile(d[wcol].values,0.9)); w=None if w is None else w/w.sum()
        out.append(d.sample(n, random_state=seed, weights=w))
    got=set(pd.concat(out).model) ; miss=[c for c in cls if c not in got]
    for m in miss: d=p[p.model==m]; out.append(d.sample(min(PER,len(d)),random_state=seed))
    return pd.concat(out)
kb=p.flag_kb_proxy.astype(bool)
kbok=p.model.map(p[kb].model.value_counts()).fillna(0)>=1000
V={'rand':samp(np.ones(len(p),bool)),'mw':samp(np.ones(len(p),bool),'match_weight'),
   'kbpref':samp((kb|~kbok).values),'nokb':samp((~kb).values),
   'reason_def':samp(p.gen_reasoning.isin(['default','unknown']).values)}
for name,d in V.items():
    vc=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=300000,sublinear_tf=True)
    vw=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=200000,sublinear_tf=True)
    X=hstack([vc.fit_transform(d.text),vw.fit_transform(d.text)]).tocsr(); Xt=hstack([vc.transform(tr.text),vw.transform(tr.text)]).tocsr()
    m=LinearSVC(C=0.3).fit(X,np.searchsorted(cls,d.model.values)); pr=m.decision_function(Xt).argmax(1)
    rec={c:round(float(np.mean(pr[y==k]==k)),2) for k,c in enumerate(cls)}
    print(name, len(d), 'train bacc', round(ba(pr),4), {c:rec[c] for c in ['glm-5.3','glm-5.3-flash','claude-fable-5','gemini-3.7-flash','gpt-5.6-sol','kimi-k3']}, flush=True)
