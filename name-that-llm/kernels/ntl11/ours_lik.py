# ntl11 (yasunorim, kaggle-notes #26, 12-19): own "lab-proxy likelihood" features.
# Idea (own code; the public top uses the GLM model's own likelihood, which needs >100 GB GGUF segments we do not run):
# a paragraph written by a model of lab X tends to be more predictable for an open model of the same lab than for a
# neutral model. We score every paragraph with a few open causal LMs and keep per-text summaries of the token
# log-probabilities. Ratios between models (e.g. GLM-4-9B minus Llama-3.1-8B) cancel most of the topic difficulty.
#   lik_features(texts, model_dir, log) -> (N, F) float32 array, names = FEAT_NAMES
# Each model runs alone: one GPU when it fits, else device_map="auto" over the GPUs. fp16 with a non-finite check;
# rows whose logits are not finite get NaN features (the classifier fills them with the column median).
import os, time, math, glob
import numpy as np

FEAT_NAMES = ["lp_mean", "lp_std", "ent_mean", "lp_plus_ent", "top1", "top10", "lp_q10", "lp_q50", "lp_head32", "ntok"]

def find_model(root, key):
    """the directory holding config.json whose path contains key (e.g. 'glm-4-9b-0414')"""
    c = sorted({os.path.dirname(p) for p in glob.glob(f"{root}/**/config.json", recursive=True) if key in p.lower()}, key=len)
    return c[0] if c else None

def _summ(lp, ent, rk):
    n = len(lp)
    if n == 0: return [np.nan] * len(FEAT_NAMES)
    return [lp.mean(), lp.std(), ent.mean(), (lp + ent).mean(), (rk == 0).mean(), (rk < 10).mean(),
            np.quantile(lp, 0.1), np.quantile(lp, 0.5), lp[:32].mean(), float(n)]

def lik_features(texts, mdir, log=print, maxlen=320, tok_budget=6144, dtype="fp16"):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mdir)
    dt = torch.float16 if dtype == "fp16" else torch.float32
    ng = torch.cuda.device_count()
    # parameter bytes from the safetensors files decide one GPU vs auto
    sz = sum(os.path.getsize(p) for p in glob.glob(f"{mdir}/*.safetensors")) * (2 if dtype == "fp32" else 1)
    one = sz < 12.5e9 or ng < 2
    kw = dict(dtype=dt, low_cpu_mem_usage=True)
    if one: kw["device_map"] = {"": 0}
    else: kw["device_map"] = "auto"; kw["max_memory"] = {i: "13GiB" for i in range(ng)}
    try:
        model = AutoModelForCausalLM.from_pretrained(mdir, **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype"); model = AutoModelForCausalLM.from_pretrained(mdir, **kw)
    model.eval()
    dev0 = next(model.parameters()).device
    bos = tok.bos_token_id
    enc = tok(list(texts), add_special_tokens=False, truncation=True, max_length=maxlen - 1)["input_ids"]
    if bos is None: bos = tok.eos_token_id
    enc = [[bos] + e for e in enc]
    log(f"lik {os.path.basename(mdir)} loaded in {time.time()-t0:.0f}s one_gpu={one} bytes={sz/1e9:.1f}G rows={len(enc)}")
    order = np.argsort([len(e) for e in enc]); F = np.full((len(enc), len(FEAT_NAMES)), np.nan, np.float32)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    nonfin = 0; i = 0; done = 0
    with torch.no_grad():
        while i < len(order):
            L = len(enc[order[min(len(order) - 1, i)]]); bs = max(1, tok_budget // max(L, 1))
            idx = order[i:i + bs]; L = max(len(enc[j]) for j in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long); am = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                e = enc[j]; ids[r, :len(e)] = torch.tensor(e); am[r, :len(e)] = 1
            ids, am = ids.to(dev0), am.to(dev0)
            try:
                out = model(input_ids=ids, attention_mask=am).logits  # (B, L, V)
            except torch.OutOfMemoryError:   # 12-19 probe: Llama-3.1-8B / Qwen3-4B ran out at 6,144 tokens; halve and retry
                del ids, am; torch.cuda.empty_cache(); tok_budget = max(256, tok_budget // 2)
                log(f"  OOM, token budget -> {tok_budget}"); continue
            for r, j in enumerate(idx):
                n = int(am[r].sum()) - 1
                if n <= 0: continue
                lg = out[r, :n].float(); tgt = ids[r, 1:n + 1]
                if not torch.isfinite(lg).all(): nonfin += 1; continue
                ls = torch.log_softmax(lg, -1); lp = ls.gather(1, tgt[:, None])[:, 0]
                ent = -(ls.exp() * ls).sum(-1); rk = (lg > lg.gather(1, tgt[:, None])).sum(-1)
                F[j] = _summ(lp.cpu().numpy(), ent.cpu().numpy(), rk.cpu().numpy())
            del out
            i += len(idx); done += len(idx)
            if done % 1000 < len(idx): log(f"  {done}/{len(enc)} {time.time()-t0:.0f}s")
    log(f"lik {os.path.basename(mdir)} done {time.time()-t0:.0f}s nonfinite_rows={nonfin}")
    del model; torch.cuda.empty_cache()
    return F, nonfin

# ---- classifier on the features (same code for the OOF tool and the submission kernel) ----------------------------------
MODEL_ORDER = ["glm4_9b", "llama31_8b", "qwen3_4b_base", "qwen3_8b_inst"]
REF = "llama31_8b"   # neutral reference for the ratios
RATIO_COLS = [0, 2, 3, 4, 7]   # lp_mean, ent_mean, lp_plus_ent, top1, lp_q50

def make_X(Fd, models=None):
    """Fd: name -> (N, len(FEAT_NAMES)). Raw summaries of every model + differences to the neutral model + glm minus qwen8."""
    ms = [m for m in (models or MODEL_ORDER) if m in Fd]
    cols = [Fd[m][:, :9] for m in ms]
    if REF in Fd:
        cols += [Fd[m][:, RATIO_COLS] - Fd[REF][:, RATIO_COLS] for m in ms if m != REF]
    if "glm4_9b" in Fd and "qwen3_8b_inst" in Fd:
        cols.append(Fd["glm4_9b"][:, RATIO_COLS] - Fd["qwen3_8b_inst"][:, RATIO_COLS])
    ms0 = ms[0] if ms else None
    X = np.hstack(cols + ([np.log1p(Fd[ms0][:, 9:10])] if ms0 else []))
    return X.astype(np.float64)

def fit_predict(Xfit, yfit, Xapp, K, C=0.1, sample_weight=None):
    """median fill + standardise on the fit rows, class-balanced multinomial LR; returns row-z-scored decision values."""
    from sklearn.linear_model import LogisticRegression
    med = np.nanmedian(Xfit, 0); med = np.where(np.isfinite(med), med, 0.0)
    f = lambda X: np.where(np.isfinite(X), X, med)
    A, B = f(Xfit), f(Xapp); mu, sd = A.mean(0), A.std(0) + 1e-9; A, B = (A - mu) / sd, (B - mu) / sd
    A, B = np.clip(A, -8, 8), np.clip(B, -8, 8)
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    m.fit(A, yfit, sample_weight=sample_weight)
    D = np.full((len(B), K), 0.0); D[:, m.classes_] = m.decision_function(B)
    return (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)
