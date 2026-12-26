# ==== ours (yasunorim): ntl10 Qwen3-4B LoRA reader, inference (kaggle-notes #26, 12-19) ====
# Weights: base from Kaggle Models qwen-lm/qwen-3/Transformers/4b-base/1, LoRA + head from our GPU session
# yasunorim/ntl-qlr4-train (kernels/ntl10/qlr4_train.py; or yasunorim/ntl-qlr4-resume if training needed a second run).
# Same merge-into-the-weights inference as kernels/ntl9/ours_qlr.py (W += s * B @ A, done on the GPU in fp32, then cast),
# plus: one merged copy per visible GPU (T4 x2 = two copies of ~8 GB fp16), each scoring a strided share of the
# length-sorted rows in its own thread. Falls back to one GPU if the second copy does not load. Returns (n, 18) row-wise
# z-scored logits in the order of `cls`. 12-25: `adapter` picks the output folder (ntl13-tpu writes qlr_all18/ and qlr_fam/).
import glob, json, os, time, threading
import numpy as np


def _load_merged(bc, sd, rep, dev, amp, log):
    import torch
    from transformers import AutoModel
    if dev.startswith("cuda"):
        bb = AutoModel.from_pretrained(bc, dtype=torch.float16, device_map={"": dev}, low_cpu_mem_usage=True)
    else:
        bb = AutoModel.from_pretrained(bc, dtype=torch.float32)
    bb = (bb.half() if amp else bb.float()).to(dev).eval()
    r = rep.get("r", 16); s = rep.get("alpha", 32) / r
    T = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"); n = 0
    with torch.no_grad():
        for name, mod in bb.named_modules():
            if name.split(".")[-1] in T and isinstance(mod, torch.nn.Linear):
                A = sd[f"bb.{name}.A"].to(dev, torch.float32); B = sd[f"bb.{name}.B"].to(dev, torch.float32)
                mod.weight.copy_((mod.weight.float() + s * (B @ A)).to(mod.weight.dtype)); n += 1
    assert n == sum(1 for k in sd if k.endswith(".A")), f"lora layers do not match ({n})"
    head = torch.nn.Linear(sd["head.weight"].shape[1], sd["head.weight"].shape[0])
    head.load_state_dict({"weight": sd["head.weight"], "bias": sd["head.bias"]}); head.to(dev)
    log("qlr4 merged copy on", dev, "lora layers", n)
    return bb, head, n


def qlr4_scores(texts, cls, maxlen=256, bs=16, log=print, root_in="/kaggle/input", size="4b", max_gpus=2, raw=False, devices=None, adapter="qlr"):
    import torch
    from transformers import AutoTokenizer
    t0 = time.time()
    # adapter: the output folder holding lora.pt + report.json ("qlr" = ntl10 GPU session; "qlr_all18" / "qlr_fam" = the JAX
    # TPU session yasunorim/ntl13-tpu, same torch names, its report names the base under "base" instead of "model")
    lp = sorted(glob.glob(f"{root_in}/**/{adapter}/lora.pt", recursive=True), key=len); assert lp, f"no {adapter}/lora.pt"
    assert len(lp) == 1, f"more than one {adapter}/lora.pt mounted: {lp}"
    root = os.path.dirname(lp[0]); rep = json.load(open(f"{root}/report.json")); assert list(rep["classes"]) == list(cls), "class order"
    assert (f"qwen3-{size}-base" in rep.get("model", "") or f"/{size}-base/" in rep.get("base", "").lower()
            or (size == "4b" and "/qlr_all18/" in rep.get("start", ""))), f"adapter is not for {size}: {rep.get('model') or rep.get('base')}"   # 12-26: ntl14-dom starts from the 4B all18 adapter
    if "finished" in rep and not rep["finished"]: log("WARNING: the adapter's training stopped before the planned steps", rep.get("steps"), rep.get("steps_planned"))
    bc = sorted({os.path.dirname(p) for p in glob.glob(f"{root_in}/**/config.json", recursive=True)
                 if "qwen" in p.lower() and f"/{size}-base/" in p.lower()}, key=len); assert bc, f"no qwen3 {size}-base"
    ng = min(max_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    amp = ng > 0
    if not amp: torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(bc[0])
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    sd = torch.load(lp[0], map_location="cpu")
    devs = devices or [f"cuda:{i}" for i in range(ng)] or ["cpu"]; models = []   # devices: test hook (e.g. ["cpu", "cpu"])
    for d in devs:
        try:
            models.append((d,) + _load_merged(bc[0], sd, rep, d, amp, log)[:2])
        except Exception as e:   # the first copy must load; a failed second copy only costs speed
            if not models: raise
            log("qlr4: second copy failed, one GPU only:", repr(e)); torch.cuda.empty_cache(); break
    X = tok(list(texts), truncation=True, max_length=maxlen)["input_ids"]; srt = np.argsort([len(x) for x in X])
    out = np.zeros((len(X), len(cls)), np.float32); errs = []; W = len(models)

    def run(k):
        dev, bb, head = models[k]; mine = srt[k::W]
        try:
            with torch.no_grad(), torch.autocast("cuda" if amp else "cpu", dtype=torch.float16, enabled=amp):
                for st in range(0, len(mine), bs):
                    idx = mine[st:st + bs]; L = max(len(X[i]) for i in idx)
                    ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long); m = torch.zeros((len(idx), L), dtype=torch.long)
                    for rr, i in enumerate(idx):
                        ids[rr, :len(X[i])] = torch.tensor(X[i]); m[rr, :len(X[i])] = 1
                    ids, m = ids.to(dev), m.to(dev)
                    h = bb(input_ids=ids, attention_mask=m).last_hidden_state; mm = m.unsqueeze(-1).to(h.dtype)
                    v = ((h * mm).sum(1) / mm.sum(1).clamp(min=1.0)).float()
                    out[idx] = head(v).float().cpu().numpy()
        except Exception as e:
            errs.append(repr(e))

    th = [threading.Thread(target=run, args=(k,)) for k in range(W)]
    [t.start() for t in th]; [t.join() for t in th]
    assert not errs, f"qlr4 scoring failed: {errs}"
    log("qlr4 reader rows", len(X), "copies", W, [d for d, _, _ in models], "minutes", round((time.time() - t0) / 60, 1),
        "train-side report", rep.get("train_bacc"), "steps", rep.get("steps"))
    assert np.isfinite(out).all(), "non-finite qlr4 logits"
    if raw: return out
    return (out - out.mean(1, keepdims=True)) / (out.std(1, keepdims=True) + 1e-9)
