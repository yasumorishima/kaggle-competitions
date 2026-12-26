# ntl16-lik-probe (GPU T4 x2, no submission): own likelihood features (ours_lik.py) of Gemma-3-4B-pt, Gemma-4-E4B, Llama-3.2-3B
# and Qwen3-4B-base on every train.csv row -> /kaggle/working/lik/<name>.npy (train order) + report.json. Judge: tools/ntl16_oof.py.
import json, pathlib
here = pathlib.Path(__file__).resolve().parent
main = (here / "ours_lik.py").read_text() + '''
import json, glob, os, pandas as pd, numpy as np, time
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
tr = pd.read_csv(sorted(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True))[0])
os.makedirs("/kaggle/working/lik", exist_ok=True); rep = {"ids": tr.id.tolist(), "feats": FEATS, "models": {}}
def find(pat):
    c = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if pat in p.lower()}, key=len)
    return c[0] if c else None
for name, pat in [("gemma3_4b", "gemma-3-4b-pt"), ("llama32_3b", "/3b/"), ("gemma4_e4b", "gemma-4-e4b"), ("qwen3_4b", "4b-base")]:
    d = find(pat); log(name, d)
    if not d: rep["models"][name] = "missing"; continue
    try:
        F = lik_features(tr.text.values, d, log=log); assert np.isfinite(F).all(), "non-finite"
        np.save(f"/kaggle/working/lik/{name}.npy", F); rep["models"][name] = d
        log(name, "per-model mean lp by class", tr.assign(v=F[:, 0]).groupby("model").v.mean().round(3).to_dict())
    except Exception as e:
        rep["models"][name] = "failed: " + repr(e)[:300]; log(name, "failed", repr(e))
    json.dump(rep, open("/kaggle/working/lik/report.json", "w"))
log("done", rep["models"])
'''
compile(main, "main", "exec"); d = here / "probe"; d.mkdir(exist_ok=True); (d / "main.py").write_text(main)
m = dict(id="yasunorim/ntl16-lik-probe", title="ntl16-lik-probe", code_file="main.py", language="python", kernel_type="script",
         is_private=True, enable_gpu=True, enable_tpu=False, machine_shape="NvidiaTeslaT4", enable_internet=False, dataset_sources=[],
         competition_sources=["name-that-llm"], kernel_sources=[],
         model_sources=["google/gemma-3/Transformers/gemma-3-4b-pt/1", "metaresearch/llama-3.2/Transformers/3b/1",
                        "google/gemma-4/Transformers/gemma-4-e4b/1", "qwen-lm/qwen-3/Transformers/4b-base/1"])
(d / "kernel-metadata.json").write_text(json.dumps(m, indent=1)); print("wrote", d)
