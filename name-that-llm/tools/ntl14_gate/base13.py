# ntl13 stack OOF (S13 = base + 8*z(all18) + 3*Rb) ; shared loader for ntl14 experiments
import os, json, runpy, importlib.util, numpy as np
R=os.environ["R"]; S=os.environ["S"]; D=f"{S}/data/ntl"
C = runpy.run_path(os.path.join(R, "tools/gap1219/cur.py"))
globals().update({k: C[k] for k in ("tr","cls","y","g","N","K","base","fam","ba","boot","halves","z")})
sp = importlib.util.spec_from_file_location("og", os.path.join(R, "kernels/ntl12/ours_glmflash.py"))
OG = importlib.util.module_from_spec(sp); sp.loader.exec_module(OG)
def load(d, tag):
    r = json.load(open(f"{d}/report.json")); o = list(r["orders"])[0]; return np.load(f"{d}/{tag}_o{o}.npz")["F"]
cache=f"{S}/tasks/ntl14/Rb.npy"
if os.path.exists(cache): Rb=np.load(cache)
else:
    Xb = OG.reader_X(load(f"{D}/ntl12-flash-train/lik", "flash"), load(f"{D}/ntl12-glm53-train/lik", "glm53"))
    up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
    Rb = np.zeros((N, K))
    for f in range(5):
        a = fold != f; Rb[~a] = OG.reader_fit_predict(Xb[a], y[a], Xb[~a], K, C=0.1)
    np.save(cache, Rb)
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
A18 = np.load(f"{D}/ntl13-tpu/qlr_all18/train_logits.npy").astype(float)
S13 = base + 8.0*z(A18) + 3.0*Rb
P13 = fam(S13).argmax(1)
FAM = {"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}
