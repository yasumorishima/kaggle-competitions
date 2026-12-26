# ==== ours (yasunorim): ntl16 likelihood features of small open models of OTHER families (kaggle-notes #26, 12-26) ==========
# Why: the only parts that moved the ntl12/13 stack were outside information (pool rows; GLM's own likelihood). The remaining
# loss is inside gpt-5.x and gemini-flash. Gemma (Google, Gemini's sibling: same tokenizer family and data lineage) and Llama
# (a neutral reference) may read Gemini versions / GPT versions differently: how surprising each text is under each model,
# and the ratio between models. Per text and model: token log-prob and entropy statistics (13 numbers).
# Use: lik_features(texts, model_dir) -> (N, 13) float32. Plain transformers causal LM, fp32 split over the GPUs (T4 has no bf16;
# Gemma in fp16 can overflow), batch by length.
import numpy as np, time, os, glob
FEATS = ["lp_mean", "lp_std", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "ent_mean", "ent_std", "lp_plus_ent", "top1", "top10", "log_ntok"]
def lik_features(texts, model_dir, maxlen=320, bs=2, log=print):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time(); tok = AutoTokenizer.from_pretrained(model_dir)
    kw = dict(dtype=torch.float32, low_cpu_mem_usage=True)
    if torch.cuda.is_available(): kw["device_map"] = "auto"
    m = AutoModelForCausalLM.from_pretrained(model_dir, **kw).eval(); dev = next(m.parameters()).device
    bos = tok.bos_token_id
    X = [([bos] if bos is not None else []) + tok(t, add_special_tokens=False)["input_ids"][:maxlen] for t in texts]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = np.zeros((len(X), len(FEATS)), np.float32); srt = np.argsort([len(x) for x in X])
    with torch.no_grad():
        for s in range(0, len(X), bs):
            idx = srt[s:s + bs]; L = max(len(X[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long); am = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx): ids[r, :len(X[i])] = torch.tensor(X[i]); am[r, :len(X[i])] = 1
            lgs = m(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits
            for r, i in enumerate(idx):      # one row at a time: a 262k vocabulary x 320 tokens is 335 MB in fp32
                n = len(X[i]) - 1; lsm = torch.log_softmax(lgs[r, :n].float(), -1); tgt = ids[r, 1:n + 1].to(lsm.device)
                lp = lsm.gather(-1, tgt[:, None])[:, 0]; ent = -(lsm.exp() * lsm).sum(-1); rank = (lsm > lp[:, None]).sum(-1)
                a, e, k = lp.cpu().numpy(), ent.cpu().numpy(), rank.cpu().numpy(); del lsm
                out[i] = [a.mean(), a.std(), *np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9]), e.mean(), e.std(), (a + e).mean(),
                          (k == 0).mean(), (k < 10).mean(), np.log(n)]
            del lgs
            if s % (bs * 200) == 0: log("lik", os.path.basename(model_dir.rstrip("/")), s, len(X), round(time.time() - t0))
    del m; torch.cuda.empty_cache(); log("lik done", model_dir, round(time.time() - t0), "s"); return out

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
