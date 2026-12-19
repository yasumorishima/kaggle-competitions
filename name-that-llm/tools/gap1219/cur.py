# shared loader: current best (p18famev + 8*Z4) OOF on train; prompt-grouped
import sys, json, os, importlib.util
import numpy as np, pandas as pd
S=os.environ['S']; R=os.environ['R']
def mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
FE = mod("fe", f"{R}/kernels/ntl6/ours_famev.py")
D=f"{S}/data/ntl"; OD=f"{D}/ntl9qlr_out1219/files/ntl9"
tr = pd.read_csv(f"{D}/dbt/in/name-that-llm/train.csv")
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K=len(cls)
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values; N=len(y)
L0 = np.load(f"{OD}/oof_logp.npy").astype(float); H = np.load(f"{D}/conf1212/p18_confusion_H.npy").astype(float)
E = np.load(f"{D}/famev1210/own_famev_evidence.npz"); P18=E["P18"]; Ffam={k:E[f"F_{k}"] for k in FE.FAMILIES}
def z(LD): return (LD - LD.mean(1, keepdims=True)) / (LD.std(1, keepdims=True) + 1e-9)
Z4 = z(np.load(f"{D}/qlr4_1219/train_logits.npy").astype(float)); Z17=z(np.load(f"{D}/qlr1219/train_logits.npy").astype(float))
base = L0 + 0.25*H + 0.35*P18
def fam(S_): return FE.apply_famev(S_, Ffam, list(cls), 0.5, 0.4)[0]
def ba(p, idx=None):
    idx = np.arange(N) if idx is None else idx
    return float(np.mean([np.mean(p[idx][y[idx]==k]==k) for k in range(K) if (y[idx]==k).any()]))
def boot(pn, pb, idx=None, B=1000):
    idx = np.arange(N) if idx is None else idx
    gi=g[idx]; uo=np.unique(gi); rows={k: idx[gi==k] for k in uo}; r=np.random.RandomState(0); bs=[]
    for _ in range(B):
        s=np.concatenate([rows[k] for k in r.choice(uo,len(uo))]); bs.append(ba(pn,s)-ba(pb,s))
    return np.percentile(bs,[2.5,97.5]).round(4).tolist()
halves = np.array_split(np.random.RandomState(7).permutation(np.unique(g)), 2)
CUR = fam(base + 8.0*Z4)
