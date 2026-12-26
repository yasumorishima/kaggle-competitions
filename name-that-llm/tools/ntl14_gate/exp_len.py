# within-family style/length head fit on train only (prompt-grouped 5-fold = same folds as the ntl13 OOF)
import re, os, sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
S=os.environ["S"]; D=f"{S}/data/ntl"; OUT=f"{S}/tasks/ntl14/feat"
tr=pd.read_csv(f"{D}/dbt/in/name-that-llm/train.csv"); g=tr.prompt_id.values
up=np.unique(g); fo={p:i%5 for i,p in enumerate(np.random.RandomState(11).permutation(up))}; fold=np.array([fo[p] for p in g])
def f(t):
    w=t.split(); s=[x for x in re.split(r'(?<=[.!?])\s+',t.strip()) if x]; n=len(w)
    return [np.log(len(t)), np.log(n), len(s), n/max(1,len(s)), np.mean([len(x) for x in w]), len(set(x.lower() for x in w))/np.sqrt(n),
            t.count('—'), t.count(';'), t.count(':'), t.count(',')/n, t.count('('), sum(t.count(c) for c in '“”‘’'), t.count('"'), t.count('-'),
            t.count('?'), sum(c.isdigit() for c in t)>0, t.strip()[-1:]=='.', max(len(x.split()) for x in s), min(len(x.split()) for x in s)]
X=np.array([f(t) for t in tr.text],float)
which=sys.argv[2] if len(sys.argv)>2 else "all"
if which=="len": X=X[:,[0,1,2,3,17,18]]
FAMS={"gpt":["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra"],"gemini":["gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"]}
C=float(sys.argv[1])
for fn,v in FAMS.items():
    m=tr.model.isin(v).values; yy=np.array([v.index(q) if q in v else -1 for q in tr.model])
    O=np.zeros((len(tr),len(v))); acc=[]
    for k in range(5):
        a=m&(fold!=k); clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000)).fit(X[a],yy[a])
        O[fold==k]=clf.decision_function(X[fold==k])
    pr=O.argmax(1); print(fn, which, C, "inside BA alone", round(np.mean([np.mean(pr[(yy==i)]==i) for i in range(len(v))]),4))
    np.save(f"{OUT}/{fn}_sty_{which}_C{C}.npy",O.astype(np.float32))
