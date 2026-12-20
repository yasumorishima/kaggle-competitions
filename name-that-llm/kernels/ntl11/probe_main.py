# ntl11 probe (yasunorim, kaggle-notes #26, 12-19): own lab-proxy likelihood features on train.csv (2,699 rows) and a
# 120-per-class sample of the Open Pool v19 (filtered like the LoRA readers). No submission. Output: lik/<name>.npz + report.json.
import os, sys, json, time, glob
import numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/tmp/ntl11")
from ours_lik import lik_features, find_model, FEAT_NAMES
T0 = time.time(); IN = "/kaggle/input"; OUT = "/kaggle/working/lik"; os.makedirs(OUT, exist_ok=True)
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)) or sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))
tr = pd.read_csv(trf[0]); cls = sorted(tr.model.unique())
pf = sorted(glob.glob(f"{IN}/**/ntl_open_pool.parquet", recursive=True))
p = pd.read_parquet(pf[0], columns=["text", "model", "flag_train_prompt_regen", "flag_near_train_prompt", "max_cos_train",
                                    "max_sim_train_prompt", "n_words", "prompt_group"]).iloc[:238750]
p = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
      & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300) & p.model.isin(cls)]
ps = pd.concat([d.sample(min(120, len(d)), random_state=3) for _, d in p.groupby("model")])
texts = list(tr.text.values) + list(ps.text.values)
meta = dict(n_train=len(tr), n_pool=len(ps), train_ids=tr.id.tolist(), pool_rows=[int(i) for i in ps.index],
            pool_model=ps.model.tolist(), pool_group=ps.prompt_group.astype(str).tolist(), feat=FEAT_NAMES, models={})
log("rows", len(tr), len(ps))
MODELS = [("glm4_9b", "glm-4-9b-0414", "fp16"), ("llama31_8b", "llama-3-1-8b", "fp16"),
          ("qwen3_4b_base", "4b-base", "fp16"), ("qwen3_8b_inst", "qwen-3/transformers/8b/", "fp16")]
for name, key, dt in MODELS:
    md = find_model(IN, key)
    if md is None: log("missing model", key); meta["models"][name] = "missing"; continue
    try:
        F, nf = lik_features(texts, md, log=log, dtype=dt)
        np.savez_compressed(f"{OUT}/{name}.npz", F=F); meta["models"][name] = dict(dir=md, nonfinite=int(nf),
            nan_rows=int(np.isnan(F[:, 0]).sum()))
    except Exception as e:
        import traceback; traceback.print_exc(); meta["models"][name] = f"failed: {type(e).__name__}: {str(e)[:300]}"
    json.dump(meta, open(f"{OUT}/report.json", "w"))
meta["minutes"] = round((time.time() - T0) / 60, 1); json.dump(meta, open(f"{OUT}/report.json", "w"))
log("done", {k: (v if isinstance(v, str) else v.get("nan_rows")) for k, v in meta["models"].items()})
