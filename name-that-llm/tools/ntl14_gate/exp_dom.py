# in-domain check (CPU proxy): within-family TF-IDF reader trained on (pool), (train folds only), (pool + train folds x weight)
# prompt-grouped 5-fold on train, same folds as ntl13 OOF. Writes within-family decision scores per variant.
import os, sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.svm import LinearSVC
from scipy import sparse
S=os.environ["S"]; D=f"{S}/data/ntl"; OUT=f"{S}/tasks/ntl14/feat"
famname=sys.argv[1]; WTS=[float(x) for x in sys.argv[2].split(",")]
FAM={"gpt":["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra"],"gemini":["gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"]}[famname]
p=pd.read_parquet(f"{D}/pool_v19/ntl_open_pool.parquet",columns=["text","model"]); p=p[p.model.isin(FAM)].reset_index(drop=True)
if len(sys.argv)>3: p=p.sample(n=min(len(p),int(sys.argv[3])),random_state=0).reset_index(drop=True)
tr=pd.read_csv(f"{D}/dbt/in/name-that-llm/train.csv"); g=tr.prompt_id.values
up=np.unique(g); fo={q:i%5 for i,q in enumerate(np.random.RandomState(11).permutation(up))}; fold=np.array([fo[q] for q in g])
hv_w=HashingVectorizer(ngram_range=(1,2),n_features=2**20,alternate_sign=False,norm=None)
hv_c=HashingVectorizer(analyzer="char_wb",ngram_range=(3,5),n_features=2**20,alternate_sign=False,norm=None,lowercase=False)
def X(t): return sparse.hstack([hv_w.transform(t),hv_c.transform(t)]).tocsr()
Xp=X(p.text.values); Xt=X(tr.text.values); tf=TfidfTransformer(sublinear_tf=True).fit(sparse.vstack([Xp,Xt])); Xp=tf.transform(Xp); Xt=tf.transform(Xt)
yp=np.array([FAM.index(m) for m in p.model]); mt=tr.model.isin(FAM).values; yt=np.array([FAM.index(m) if m in FAM else -1 for m in tr.model])
def acc(O): pr=O.argmax(1); return round(float(np.mean([np.mean(pr[yt==i]==i) for i in range(len(FAM))])),4)
for wt in WTS:
    O=np.zeros((len(tr),len(FAM)))
    for k in range(5):
        a=mt&(fold!=k)
        if wt<0:   # train only
            Xa,ya,sw=Xt[a],yt[a],None
        else:
            Xa=sparse.vstack([Xp,Xt[a]]) if wt>0 else Xp; ya=np.r_[yp,yt[a]] if wt>0 else yp
            sw=np.r_[np.ones(len(yp)),np.full(a.sum(),wt)] if wt>0 else None
        clf=LinearSVC(C=0.3,class_weight="balanced").fit(Xa,ya,sample_weight=sw); O[fold==k]=clf.decision_function(Xt[fold==k])
        if wt==0: O[:]=clf.decision_function(Xt); break
    tag={-1:"tronly",0:"pool"}.get(wt,f"pooltr{wt:g}")
    np.save(f"{OUT}/{famname}_dom_{tag}.npy",O.astype(np.float32)); print(famname,tag,"inside BA alone",acc(O),flush=True)
