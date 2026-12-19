# ==== ours (yasunorim): ntl9 Qwen3-1.7B LoRA reader, inference (kaggle-notes #26, 12-18) ====
# Weights: base from Kaggle Models qwen-lm/qwen-3/Transformers/1.7b-base/1, LoRA + head from our GPU session
# yasunorim/ntl-qlr-train (kernels/ntl9/qlr_train.py). Returns (n, 18) z-scored logits in the order of `cls`.
import glob, json, os, time, math
import numpy as np


def qlr_scores(texts, cls, maxlen=256, bs=32, log=print, root_in="/kaggle/input"):
    import torch
    from transformers import AutoModel, AutoTokenizer
    lp = sorted(glob.glob(f"{root_in}/**/qlr/lora.pt", recursive=True), key=len); assert lp, "no qlr/lora.pt"
    root = os.path.dirname(lp[0]); rep = json.load(open(f"{root}/report.json")); assert list(rep["classes"]) == list(cls), "class order"
    bc = sorted({os.path.dirname(p) for p in glob.glob(f"{root_in}/**/config.json", recursive=True)
                 if "qwen" in p.lower() and "1.7b" in p.lower()}, key=len); assert bc, "no qwen3 1.7b base"
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda"
    if not amp: torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(bc[0])
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    bb = AutoModel.from_pretrained(bc[0], dtype=torch.float16 if amp else torch.float32)
    bb = (bb.half() if amp else bb.float()).eval()
    sd = torch.load(lp[0], map_location="cpu"); r = rep.get("r", 16); s = rep.get("alpha", 32) / r
    T = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"); n = 0
    with torch.no_grad():   # merge LoRA into the base weights: W += s * B @ A
        for name, mod in bb.named_modules():
            if name.split(".")[-1] in T and isinstance(mod, torch.nn.Linear):
                A = sd[f"bb.{name}.A"]; B = sd[f"bb.{name}.B"]
                mod.weight += (s * (B @ A)).to(mod.weight.dtype); n += 1
    assert n == sum(1 for k in sd if k.endswith(".A")), "lora layers do not match"
    head = torch.nn.Linear(sd["head.weight"].shape[1], sd["head.weight"].shape[0])
    head.load_state_dict({"weight": sd["head.weight"], "bias": sd["head.bias"]}); bb.to(dev); head.to(dev)
    X = tok(list(texts), truncation=True, max_length=maxlen)["input_ids"]; order = np.argsort([len(x) for x in X])
    out = np.zeros((len(X), len(cls)), np.float32); t0 = time.time()
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
        for st in range(0, len(X), bs):
            idx = order[st:st + bs]; L = max(len(X[i]) for i in idx)
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long); m = torch.zeros((len(idx), L), dtype=torch.long)
            for rr, i in enumerate(idx):
                ids[rr, :len(X[i])] = torch.tensor(X[i]); m[rr, :len(X[i])] = 1
            ids, m = ids.to(dev), m.to(dev)
            h = bb(input_ids=ids, attention_mask=m).last_hidden_state; mm = m.unsqueeze(-1).to(h.dtype)
            v = ((h * mm).sum(1) / mm.sum(1).clamp(min=1.0)).float()
            out[idx] = head(v).float().cpu().numpy()
    log("qlr reader rows", len(X), "lora layers merged", n, "device", dev, "minutes", round((time.time() - t0) / 60, 1),
        "train-side report", rep.get("train_bacc"))
    assert np.isfinite(out).all(), "non-finite qlr logits"
    return (out - out.mean(1, keepdims=True)) / (out.std(1, keepdims=True) + 1e-9)
