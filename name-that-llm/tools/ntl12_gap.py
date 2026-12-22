# What is left after ntl12 (weight 3.0): loss by class, by group, top confusions, and the ceiling if each group were solved.
#   python3 -I ntl12_gap.py FLASH_DIR GLM53_DIR OUT_JSON      (env S, R as tools/gap1219/cur.py)
import sys, json, os, runpy, importlib.util
import numpy as np
FD, GD, OUT = sys.argv[1:4]
C = runpy.run_path(os.path.join(os.environ["R"], "tools/gap1219/cur.py"))
tr, cls, y, g, N, K, base, Z4, fam, ba, boot, halves = (C[k] for k in "tr cls y g N K base Z4 fam ba boot halves".split())
sp = importlib.util.spec_from_file_location("og", os.path.join(os.environ["R"], "kernels/ntl12/ours_glmflash.py"))
OG = importlib.util.module_from_spec(sp); sp.loader.exec_module(OG)
def load(d, tag):
    r = json.load(open(f"{d}/report.json")); assert r["ids"] == tr.id.tolist() and r["tag"] == tag
    return np.load(f"{d}/{tag}_o{list(r['orders'])[0]}.npz")["F"]
X = OG.reader_X(load(FD, "flash"), load(GD, "glm53"))
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
M = np.zeros((N, K))
for f in range(5): M[fold == f] = OG.reader_fit_predict(X[fold != f], y[fold != f], X[fold == f], K, C=0.1)
cur = base + 8.0 * Z4; new = cur + 3.0 * M; pb = fam(cur).argmax(1); pn = fam(new).argmax(1)
cls = list(cls); I = {c: j for j, c in enumerate(cls)}
G = {"triangle": ["glm-5.3", "glm-5.3-flash", "claude-fable-5"], "gpt": [c for c in cls if c.startswith("gpt")],
     "gemini": [c for c in cls if c.startswith("gemini")], "claude_other": [c for c in cls if c.startswith("claude") and c != "claude-fable-5"],
     "kimi": ["kimi-k3"], "qwen": [c for c in cls if c.startswith("qwen")]}
def solved(p, m):       # errors whose truth and guess are both inside the group are fixed
    s = [I[c] for c in m]; q = p.copy(); k = np.isin(y, s) & np.isin(p, s); q[k] = y[k]; return ba(q) - ba(p)
res = {"cur": round(ba(pb), 4), "ntl12": round(ba(pn), 4),
       "recall": {c: [round(float(np.mean(pb[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls)},
       "loss_by_group": {k: round(sum(float(np.mean(pn[y == I[c]] != I[c])) for c in m) / K, 3) for k, m in G.items()},
       "gain_if_group_solved_inside": {k: round(solved(pn, m), 3) for k, m in G.items()}}
cm = np.zeros((K, K), int); np.add.at(cm, (y, pn), 1); np.fill_diagonal(cm, 0)
import itertools
Z=lambda A:(A-A.mean(1,keepdims=True))
for nm,m in {"gemini_flash":[c for c in cls if c.startswith("gemini") and "flash" in c],"gpt56":[c for c in cls if c.startswith("gpt-5")]}.items():
    s=[I[c] for c in m]; r=np.isin(y,s)
    res.setdefault("within_family_bacc",{})[nm]={k:round(float(np.mean([np.mean(np.array(s)[A[y==j][:,s].argmax(1)]==j) for j in s])),4) for k,A in {"cur":fam(cur),"ntl12":fam(new),"qlr4_alone":Z4}.items()}
res["top_confusions"] = [[cls[i // K], cls[i % K], int(cm.flat[i])] for i in np.argsort(-cm.ravel())[:18]]
print(json.dumps(res, indent=1, ensure_ascii=False)); json.dump(res, open(OUT, "w"), indent=1)
