# ntl17-host (TPU v5e-8 session, only its large CPU host is used; no submission). Two 300-row d' probes in one run:
#  (1) gpt-oss-20b with our own forward (kernels/ntl17oss/ours_gptoss.py) on 75 rows of each gpt-5.x model;
#  (2) Gemma-4-26B-A4B (bf16, transformers) with our statistics (kernels/ntl16lik/ours_lik.py) on 100 rows of each gemini flash.
# Output /kaggle/working/lik/{gptoss,gemma4_26b}.npy (train order, NaN = not scored) + report.json with d' inside each family.
import json, pathlib, re
here = pathlib.Path(__file__).resolve().parent; R = here.parent
oss = (R / "ntl17oss/ours_gptoss.py").read_text(); lik = (R / "ntl16lik/ours_lik.py").read_text()
lik = lik.replace("FEATS = [", "FEATS_L = [", 1).replace("np.zeros((len(X), len(FEATS))", "np.zeros((len(X), len(FEATS_L))")
pre = '''import importlib.util as _iu, subprocess as _sp, sys as _sy
_sp.run([_sy.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.5", "safetensors", "accelerate"], check=False)
'''
main = pre + oss + "\n" + lik + '''
import pandas as pd
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
import torch; log("cpus", os.cpu_count(), "torch", torch.__version__, "ram GB", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30))
tr = pd.read_csv(sorted(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True))[0]); os.makedirs("/kaggle/working/lik", exist_ok=True)
def find(pat, bad="/original"):
    c = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if pat in p.lower() and bad not in p.lower()}, key=len); return c[0] if c else None
def dp(x, a, b):
    xa, xb = x[(tr.model == a).values & np.isfinite(x)], x[(tr.model == b).values & np.isfinite(x)]
    return float((xa.mean() - xb.mean()) / np.sqrt(0.5 * (xa.var() + xb.var()) + 1e-12))
rep = dict(ids=tr.id.tolist(), feats=FEATS, models={}, dprime={}, sec_per_row={})
JOBS = [("gptoss", "gpt-oss", ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], 75),
        ("gemma4_26b", "gemma-4-26b-a4b", ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"], 100)]
for name, pat, fam, n in JOBS:
    d = find(pat); log(name, d)
    if not d: rep["models"][name] = "missing"; continue
    rows = np.concatenate([tr.index[tr.model == m].values[:n] for m in fam]); F = np.full((len(tr), len(FEATS)), np.nan, np.float32); t1 = time.time()
    try:
        F[rows] = gptoss_features(list(tr.text.values[rows]), d, devices=["cpu"], log=log) if name == "gptoss" else lik_features(list(tr.text.values[rows]), d, bs=4, log=log)
        rep["models"][name] = d; rep["sec_per_row"][name] = round((time.time() - t1) / len(rows), 3)
        rep["dprime"][name] = {f"{a}|{b}": {f: round(dp(F[:, j], a, b), 3) for j, f in enumerate(FEATS)} for i, a in enumerate(fam) for b in fam[i + 1:]}
        rep[f"max_abs_dprime_{name}"] = round(max(abs(v) for x in rep["dprime"][name].values() for v in x.values()), 3)
        log(name, json.dumps(rep["dprime"][name])); log(name, "max |d'|", rep[f"max_abs_dprime_{name}"], "sec/row", rep["sec_per_row"][name])
    except Exception as e:
        import traceback; traceback.print_exc(); rep["models"][name] = "failed: " + repr(e)[:300]
    np.save(f"/kaggle/working/lik/{name}.npy", F); json.dump(rep, open("/kaggle/working/lik/report.json", "w"))
    import gc; gc.collect()
log("done", {k: v for k, v in rep.items() if k not in ("ids", "dprime")})
'''
compile(main, "main", "exec"); (here / "main.py").write_text(main)
m = dict(id="yasunorim/ntl17-host", title="ntl17-host", code_file="main.py", language="python", kernel_type="script", is_private=True,
         enable_gpu=False, enable_tpu=True, machine_shape="TpuV5E8", enable_internet=True, dataset_sources=[], competition_sources=["name-that-llm"],
         kernel_sources=[], model_sources=["danielhanchen/gpt-oss-20b/Transformers/default/1", "google/gemma-4/Transformers/gemma-4-26b-a4b/1"])
(here / "kernel-metadata.json").write_text(json.dumps(m, indent=1)); print("wrote", len(main))
