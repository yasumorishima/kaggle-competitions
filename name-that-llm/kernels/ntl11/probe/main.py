# ntl11 probe launcher (yasunorim, kaggle-notes #26): writes the own module, then runs the probe.
import os
os.makedirs('/kaggle/tmp/ntl11', exist_ok=True)
open('/kaggle/tmp/ntl11/ours_lik.py', 'w').write('# ntl11 (yasunorim, kaggle-notes #26, 12-19): own "lab-proxy likelihood" features.\n# Idea (own code; the public top uses the GLM model\'s own likelihood, which needs >100 GB GGUF segments we do not run):\n# a paragraph written by a model of lab X tends to be more predictable for an open model of the same lab than for a\n# neutral model. We score every paragraph with a few open causal LMs and keep per-text summaries of the token\n# log-probabilities. Ratios between models (e.g. GLM-4-9B minus Llama-3.1-8B) cancel most of the topic difficulty.\n#   lik_features(texts, model_dir, log) -> (N, F) float32 array, names = FEAT_NAMES\n# Each model runs alone: one GPU when it fits, else device_map="auto" over the GPUs. fp16 with a non-finite check;\n# rows whose logits are not finite get NaN features (the classifier fills them with the column median).\nimport os, time, math, glob\nimport numpy as np\n\nFEAT_NAMES = ["lp_mean", "lp_std", "ent_mean", "lp_plus_ent", "top1", "top10", "lp_q10", "lp_q50", "lp_head32", "ntok"]\n\ndef find_model(root, key):\n    """the directory holding config.json whose path contains key (e.g. \'glm-4-9b-0414\')"""\n    c = sorted({os.path.dirname(p) for p in glob.glob(f"{root}/**/config.json", recursive=True) if key in p.lower()}, key=len)\n    return c[0] if c else None\n\ndef _summ(lp, ent, rk):\n    n = len(lp)\n    if n == 0: return [np.nan] * len(FEAT_NAMES)\n    return [lp.mean(), lp.std(), ent.mean(), (lp + ent).mean(), (rk == 0).mean(), (rk < 10).mean(),\n            np.quantile(lp, 0.1), np.quantile(lp, 0.5), lp[:32].mean(), float(n)]\n\ndef lik_features(texts, mdir, log=print, maxlen=320, tok_budget=6144, dtype="fp16"):\n    import torch\n    from transformers import AutoTokenizer, AutoModelForCausalLM\n    t0 = time.time()\n    tok = AutoTokenizer.from_pretrained(mdir)\n    dt = torch.float16 if dtype == "fp16" else torch.float32\n    ng = torch.cuda.device_count()\n    # parameter bytes from the safetensors files decide one GPU vs auto\n    sz = sum(os.path.getsize(p) for p in glob.glob(f"{mdir}/*.safetensors")) * (2 if dtype == "fp32" else 1)\n    one = sz < 12.5e9 or ng < 2\n    kw = dict(dtype=dt, low_cpu_mem_usage=True)\n    if one: kw["device_map"] = {"": 0}\n    else: kw["device_map"] = "auto"; kw["max_memory"] = {i: "13GiB" for i in range(ng)}\n    try:\n        model = AutoModelForCausalLM.from_pretrained(mdir, **kw)\n    except TypeError:\n        kw["torch_dtype"] = kw.pop("dtype"); model = AutoModelForCausalLM.from_pretrained(mdir, **kw)\n    model.eval()\n    dev0 = next(model.parameters()).device\n    bos = tok.bos_token_id\n    enc = tok(list(texts), add_special_tokens=False, truncation=True, max_length=maxlen - 1)["input_ids"]\n    if bos is None: bos = tok.eos_token_id\n    enc = [[bos] + e for e in enc]\n    log(f"lik {os.path.basename(mdir)} loaded in {time.time()-t0:.0f}s one_gpu={one} bytes={sz/1e9:.1f}G rows={len(enc)}")\n    order = np.argsort([len(e) for e in enc]); F = np.full((len(enc), len(FEAT_NAMES)), np.nan, np.float32)\n    pad = tok.pad_token_id if tok.pad_token_id is not None else 0\n    nonfin = 0; i = 0; done = 0\n    with torch.no_grad():\n        while i < len(order):\n            L = len(enc[order[min(len(order) - 1, i)]]); bs = max(1, tok_budget // max(L, 1))\n            idx = order[i:i + bs]; L = max(len(enc[j]) for j in idx)\n            ids = torch.full((len(idx), L), pad, dtype=torch.long); am = torch.zeros((len(idx), L), dtype=torch.long)\n            for r, j in enumerate(idx):\n                e = enc[j]; ids[r, :len(e)] = torch.tensor(e); am[r, :len(e)] = 1\n            ids, am = ids.to(dev0), am.to(dev0)\n            out = model(input_ids=ids, attention_mask=am).logits  # (B, L, V)\n            for r, j in enumerate(idx):\n                n = int(am[r].sum()) - 1\n                if n <= 0: continue\n                lg = out[r, :n].float(); tgt = ids[r, 1:n + 1]\n                if not torch.isfinite(lg).all(): nonfin += 1; continue\n                ls = torch.log_softmax(lg, -1); lp = ls.gather(1, tgt[:, None])[:, 0]\n                ent = -(ls.exp() * ls).sum(-1); rk = (lg > lg.gather(1, tgt[:, None])).sum(-1)\n                F[j] = _summ(lp.cpu().numpy(), ent.cpu().numpy(), rk.cpu().numpy())\n            del out\n            i += len(idx); done += len(idx)\n            if done % 1000 < len(idx): log(f"  {done}/{len(enc)} {time.time()-t0:.0f}s")\n    log(f"lik {os.path.basename(mdir)} done {time.time()-t0:.0f}s nonfinite_rows={nonfin}")\n    del model; torch.cuda.empty_cache()\n    return F, nonfin\n')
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
