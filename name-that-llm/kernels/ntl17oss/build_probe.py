# ntl17-oss-probe (GPU T4 x2, no submission): our gpt-oss-20b forward (ours_gptoss.py) on train.csv.
# Phase 1: 300 rows (75 of each gpt-5.x model) -> d' inside gpt for the 13 statistics. Phase 2 (only if the largest |d'| >= 0.8):
# every other train row, until 8.3 h. Output /kaggle/working/lik/gptoss.npy (train order, NaN = not scored), report.json.
import json, pathlib
here = pathlib.Path(__file__).resolve().parent
main = (here / "ours_gptoss.py").read_text() + '''
import pandas as pd
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
tr = pd.read_csv(sorted(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True))[0])
d = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "gpt-oss" in p.lower() and "/original" not in p.lower()}, key=len)[0]
log("model", d, sorted(os.listdir(d))[:20])
GPT = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]; os.makedirs("/kaggle/working/lik", exist_ok=True)
p1 = np.concatenate([tr.index[tr.model == m].values[:75] for m in GPT]); F = np.full((len(tr), len(FEATS)), np.nan, np.float32)
t1 = time.time(); F[p1] = gptoss_features(list(tr.text.values[p1]), d, log=log); sec_row = (time.time() - t1) / len(p1)
def dp(x, a, b):
    xa, xb = x[(tr.model == a).values & np.isfinite(x)], x[(tr.model == b).values & np.isfinite(x)]
    return float((xa.mean() - xb.mean()) / np.sqrt(0.5 * (xa.var() + xb.var()) + 1e-12))
pairs = [(a, b) for i, a in enumerate(GPT) for b in GPT[i + 1:]]
D = {f"{a}|{b}": {f: round(dp(F[:, j], a, b), 3) for j, f in enumerate(FEATS)} for a, b in pairs}
top = max(abs(v) for x in D.values() for v in x.values())
rep = dict(ids=tr.id.tolist(), feats=FEATS, models={"gptoss": d}, phase1_rows=len(p1), sec_per_row_incl_load=round(sec_row, 3), dprime_gpt=D, max_abs_dprime=round(top, 3),
           mean_lp_by_class=tr.assign(v=F[:, 0]).groupby("model").v.mean().round(3).dropna().to_dict())
log(json.dumps(rep["dprime_gpt"])); log("max |d'|", top, "sec/row", sec_row)
np.save("/kaggle/working/lik/gptoss.npy", F); json.dump(rep, open("/kaggle/working/lik/report.json", "w"))
if top >= 0.8:
    rest = np.setdiff1d(np.arange(len(tr)), p1); t2 = time.time()
    F[rest] = gptoss_features(list(tr.text.values[rest]), d, log=log, deadline=T0 + 8.3 * 3600)
    rep.update(phase2_rows=int(np.isfinite(F[:, 0]).sum()) - len(p1), sec_per_row_phase2=round((time.time() - t2) / len(rest), 3),
               mean_lp_by_class=tr.assign(v=F[:, 0]).groupby("model").v.mean().round(3).to_dict())
    np.save("/kaggle/working/lik/gptoss.npy", F); json.dump(rep, open("/kaggle/working/lik/report.json", "w"))
log("done", {k: rep[k] for k in rep if k not in ("ids", "dprime_gpt")})
'''
compile(main, "main", "exec"); o = here / "probe"; o.mkdir(exist_ok=True); (o / "main.py").write_text(main)
m = dict(id="yasunorim/ntl17-oss-probe", title="ntl17-oss-probe", code_file="main.py", language="python", kernel_type="script", is_private=True,
         enable_gpu=True, enable_tpu=False, machine_shape="NvidiaTeslaT4", enable_internet=False, dataset_sources=[], competition_sources=["name-that-llm"],
         kernel_sources=[], model_sources=["danielhanchen/gpt-oss-20b/Transformers/default/1"])
(o / "kernel-metadata.json").write_text(json.dumps(m, indent=1)); print("wrote", o)
