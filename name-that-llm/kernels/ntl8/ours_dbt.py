# ==== ours (yasunorim): ntl8 DeBERTa-v3 reader, inference on CPU (kaggle-notes #26, 12-12) ====
# Weights: the output of our TPU session yasunorim/ntl-dbt-train (kernels/ntl8/dbt_train.py: deberta-v3 fine-tuned on the
# Open Pool v19 only, mean pooling + linear head). Returns (n, 18) z-scored logits in the order of `cls`.
import glob, json, os, time
import numpy as np


def dbt_scores(texts, cls, maxlen=256, bs=32, log=print, root_in="/kaggle/input"):
    import torch
    from transformers import AutoModel, AutoTokenizer
    bdir = sorted(glob.glob(f"{root_in}/**/dbt/backbone", recursive=True), key=len); assert bdir, "no dbt/backbone"
    root = os.path.dirname(bdir[0]); rep = json.load(open(f"{root}/report.json"))
    assert list(rep["classes"]) == list(cls), "class order differs"
    torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(bdir[0]); bb = AutoModel.from_pretrained(bdir[0], torch_dtype=torch.float32).eval()
    hd = torch.load(f"{root}/head.pt"); head = torch.nn.Linear(hd["weight"].shape[1], hd["weight"].shape[0]); head.load_state_dict(hd)
    X = tok(list(texts), truncation=True, max_length=maxlen)["input_ids"]; order = np.argsort([len(x) for x in X])
    out = np.zeros((len(X), len(cls)), np.float32); t0 = time.time()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for s in range(0, len(X), bs):
            idx = order[s:s + bs]; L = max(len(X[i]) for i in idx)
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long); m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(X[i])] = torch.tensor(X[i]); m[r, :len(X[i])] = 1
            h = bb(input_ids=ids, attention_mask=m).last_hidden_state.float(); mm = m.unsqueeze(-1).float()
            out[idx] = head((h * mm).sum(1) / mm.sum(1).clamp(min=1.0)).float().numpy()
    log("dbt reader rows", len(X), "minutes", round((time.time() - t0) / 60, 1), "train-side report", rep.get("train_bacc"))
    return (out - out.mean(1, keepdims=True)) / (out.std(1, keepdims=True) + 1e-9)
