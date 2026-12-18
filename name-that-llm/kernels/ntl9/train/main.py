# --- pin of the Open Pool v19 (from kernels/ntl6/ours_famev.py) ---
import hashlib, json
N_V19 = 238750
PREFIX_SHA = '65d649066e098194d88ceb950b983f53e4efa408a68386efa1e0d7f2f3aafafa'   # text/model/flag/prompt_group, row order
_COLS = ["text", "model", "flag_train_prompt_regen", "prompt_group", "max_cos_train", "max_sim_train_prompt",
         "flag_near_train_prompt", "n_words"]
def _ordered_sha(df):
    d = hashlib.sha256()
    for r in zip(df.text.tolist(), df.model.tolist(), df.flag_train_prompt_regen.tolist(), df.prompt_group.tolist()):
        d.update(json.dumps(list(r), ensure_ascii=False, separators=(',', ':')).encode('utf-8')); d.update(b'\n')
    return d.hexdigest()

# ==== ours (yasunorim): ntl9 own Qwen3-1.7B LoRA reader, fine-tuned on the Open Pool v19 only (kaggle-notes #26, 12-18) ====
# Why: the own line (TF-IDF/style stack + pool readers, LB 0.473) is ~0.27 below bronze (0.744). Every public 0.73 stack is
# built on LLM-sized fine-tuned readers. This is our own one: own LoRA (no peft), own pooling head, own training loop.
# Base weights: Kaggle Models qwen-lm/qwen-3/Transformers/1.7b-base/1 (a pretrained part; no internet needed).
# Data: the Open Pool v19 prefix (fingerprinted, same pin as ntl6/ntl7/ntl8), text + model label only, minus every row on or
# near a train prompt or passage. train.csv is NOT used for fitting, so the reader's train.csv scores are out-of-sample
# (tools/dbt_oof.py reads them as they stand).
# Output (/kaggle/working/qlr): lora.pt (LoRA A/B + head, fp32), report.json, train_logits.npy, train_ids.csv.
import os, sys, time, glob, json, math
T0 = time.time()
MAXLEN, PER, BS, LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 6000, 16, 2e-4, 1e-3, 1.0, 0.03, 16, 32
BUDGET_S = float(os.environ.get("QLR_BUDGET_H", "7.3")) * 3600
IN = os.environ.get("QLR_IN", "/kaggle/input"); OUT = os.environ.get("QLR_OUT", "/kaggle/working/qlr")
SMOKE = int(os.environ.get("QLR_SMOKE", "0"))
os.makedirs(OUT, exist_ok=True)
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
import numpy as np, pandas as pd, torch
import transformers
from transformers import AutoTokenizer, AutoModel, AutoConfig
DEV = "cuda" if torch.cuda.is_available() else "cpu"
log("torch", torch.__version__, "transformers", transformers.__version__, "device", DEV,
    torch.cuda.get_device_name(0) if DEV == "cuda" else "")

def find_base():
    if os.environ.get("QLR_BASE"): return os.environ["QLR_BASE"]
    c = sorted({os.path.dirname(p) for p in glob.glob(f"{IN}/**/config.json", recursive=True)
                if "qwen" in p.lower() and "1.7b" in p.lower()}, key=len)
    assert c, "no qwen3 1.7b base under /kaggle/input"; return c[0]

# ---- own LoRA -------------------------------------------------------------------------------------------------------------
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
class LoRA(torch.nn.Module):
    def __init__(self, base, r=R, alpha=ALPHA, p=0.05):
        super().__init__(); self.base = base; self.s = alpha / r; self.drop = torch.nn.Dropout(p)
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32)); torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.s
def inject(model):
    n = 0
    for name, mod in list(model.named_modules()):
        for ch, sub in list(mod.named_children()):
            if ch in TARGETS and isinstance(sub, torch.nn.Linear):
                setattr(mod, ch, LoRA(sub)); n += 1
    return n
class Reader(torch.nn.Module):
    def __init__(self, bb, K):
        super().__init__(); self.bb = bb; self.head = torch.nn.Linear(bb.config.hidden_size, K)
    def forward(self, ids, mask):
        h = self.bb(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype); v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(v.float())
def lora_state(net):
    return {k: v.detach().float().cpu() for k, v in net.state_dict().items() if k.endswith(".A") or k.endswith(".B") or k.startswith("head.")}

if __name__ == "__main__":
    # ---- data ---------------------------------------------------------------------------------------------------------------
    pf = sorted(glob.glob(f"{IN}/**/ntl_open_pool.parquet", recursive=True)); assert pf, "no ntl_open_pool.parquet"
    p = pd.read_parquet(pf[0], columns=_COLS); assert len(p) >= N_V19; p = p.iloc[:N_V19]
    if not SMOKE:
        sha = _ordered_sha(p); assert sha == PREFIX_SHA, f"pool prefix differs from v19 ({sha[:12]})"
    p = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
          & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300)].reset_index(drop=True)
    trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)) or sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))
    assert trf, "no train.csv"; tr = pd.read_csv(trf[0]); cls = sorted(tr.model.unique()); K = len(cls); assert K == 18, K
    p = p[p.model.isin(cls)]
    ug = np.array(sorted(p.prompt_group.astype(str).unique())); rs = np.random.RandomState(0)
    hold_g = set(rs.choice(ug, max(1, int(HOLD * len(ug))), replace=False)); ish = p.prompt_group.astype(str).isin(hold_g).values
    per = SMOKE or PER
    fit = pd.concat([d.sample(min(per, len(d)), random_state=1) for _, d in p[~ish].groupby("model")])
    hold = pd.concat([d.sample(min(max(20, per // 20), len(d)), random_state=1) for _, d in p[ish].groupby("model")])
    yf = np.searchsorted(cls, fit.model.values); yh = np.searchsorted(cls, hold.model.values); ytr = np.searchsorted(cls, tr.model.values)
    cnt = np.bincount(yf, minlength=K); cw = torch.tensor(len(yf) / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    log("pool after filter", len(p), "fit", len(fit), "hold", len(hold), "per class", dict(zip(cls, cnt.tolist())))

    # ---- model --------------------------------------------------------------------------------------------------------------
    BASE = find_base(); log("base", BASE)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    if SMOKE and os.environ.get("QLR_TINY"):
        cfg = AutoConfig.from_pretrained(BASE); cfg.num_hidden_layers = 2; cfg.hidden_size = 64; cfg.intermediate_size = 128
        cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.head_dim = 32; cfg.layer_types = cfg.layer_types[:2]; bb = AutoModel.from_config(cfg)
    else:
        bb = AutoModel.from_pretrained(BASE, dtype=torch.float16 if DEV == "cuda" else torch.float32)
    bb = bb.half() if DEV == "cuda" else bb.float()
    for q in bb.parameters(): q.requires_grad_(False)
    nl = inject(bb); bb.config.use_cache = False
    try: bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception as e: log("no grad checkpointing:", repr(e))
    net = Reader(bb, K).to(DEV)
    for n_, q in net.named_parameters():
        if n_.endswith(".A") or n_.endswith(".B"): q.data = q.data.float()
    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]
    log("lora layers", nl, "trainable params", sum(q.numel() for q in trainable))
    enc = lambda t: tok(list(t), truncation=True, max_length=MAXLEN)["input_ids"]
    Xf = enc(fit.text.values); Xh = enc(hold.text.values); Xt = enc(tr.text.values); log("tokenized")
    def batch(X, idx):
        L = max(len(X[i]) for i in idx); ids = np.full((len(idx), L), tok.pad_token_id, np.int64); m = np.zeros((len(idx), L), np.int64)
        for r_, i in enumerate(idx): ids[r_, :len(X[i])] = X[i]; m[r_, :len(X[i])] = 1
        return torch.from_numpy(ids).to(DEV), torch.from_numpy(m).to(DEV)
    AMP = DEV == "cuda"
    def predict(X, bs=32):
        net.eval(); order = np.argsort([len(x) for x in X]); out = np.zeros((len(X), K), np.float32)
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            for s in range(0, len(X), bs):
                idx = order[s:s + bs]; ids, m = batch(X, idx); out[idx] = net(ids, m).float().cpu().numpy()
        net.train(); return out
    def bacc(lg, y): pr = lg.argmax(1); return float(np.mean([np.mean(pr[y == k] == k) for k in range(K) if (y == k).any()]))

    heads = [q for n_, q in net.named_parameters() if n_.startswith("head.")]; loras = [q for q in trainable if all(q is not h for h in heads)]
    opt = torch.optim.AdamW([{"params": loras, "lr": LR}, {"params": heads, "lr": HLR}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP); lossf = torch.nn.CrossEntropyLoss(weight=cw)
    def step(idx):
        ids, m = batch(Xf, idx); yb = torch.from_numpy(yf[idx]).to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            lg = net(ids, m)
        loss = lossf(lg.float(), yb)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); scaler.step(opt); scaler.update(); return float(loss.detach())
    order = np.concatenate([rs.permutation(len(Xf)) for _ in range(int(math.ceil(EPOCHS)) + 1)])
    # timing on 3 real steps (lr 0 -> no update)
    base_lr = [g_["lr"] for g_ in opt.param_groups]
    for g_ in opt.param_groups: g_["lr"] = 0.0
    net.train()   # run 2 died OOM: from_pretrained leaves eval mode, where HF skips gradient checkpointing
    log("gradient checkpointing", getattr(bb, "is_gradient_checkpointing", "?"), "training", bb.training)
    while True:   # longest batch first, so an OOM shows here; halve the batch on OOM
        try:
            Lmax = np.argsort([-len(x) for x in Xf])[:BS]; step(Lmax); torch.cuda.synchronize() if AMP else None; t = time.time()
            for j in range(3): l0 = step(order[(j + 1) * BS:(j + 2) * BS])
            torch.cuda.synchronize() if AMP else None; SPS = (time.time() - t) / 3; break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); assert BS > 2, "OOM at batch 2"
            BS //= 2; log("OOM -> batch", BS)
    assert math.isfinite(l0), f"non-finite loss in timing ({l0})"
    for g_, b_ in zip(opt.param_groups, base_lr): g_["lr"] = b_
    planned = int(EPOCHS * len(Xf) / BS); pred_s = SPS / 3 * (len(Xh) + len(Xt)) / BS * 2 + 900
    avail = BUDGET_S - (time.time() - T0) - pred_s; steps = max(1, min(planned, int(avail / SPS))); warm = max(1, int(0.05 * steps))
    log(f"{SPS:.2f} s/step (bs {BS}); planned {planned} steps, budget allows {int(avail / SPS)}, running {steps}; mem "
        f"{torch.cuda.max_memory_allocated() / 2**30 if AMP else 0:.1f} GiB")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.02, (steps - s) / max(1, steps - warm))))
    deadline = T0 + BUDGET_S - pred_s; run = None; nbad = 0; t0 = time.time()
    for s in range(steps):
        l = step(order[s * BS:(s + 1) * BS]); sched.step()
        if not math.isfinite(l): nbad += 1
        else: run = l if run is None else 0.98 * run + 0.02 * l
        if s % 200 == 0 or s == steps - 1:
            log(f"step {s + 1}/{steps} loss {run} bad {nbad} {(time.time() - t0) / (s + 1):.2f} s/step")
        if s % 1000 == 999: torch.save(lora_state(net), f"{OUT}/lora.pt")
        if time.time() > deadline: log("deadline reached at step", s + 1); steps = s + 1; break
    Lh = predict(Xh); Lt = predict(Xt)
    rep = dict(model="qwen3-1.7b-base+own-lora", base=BASE, r=R, alpha=ALPHA, maxlen=MAXLEN, fit_rows=len(Xf), steps=steps, bs=BS,
               s_per_step=round(SPS, 3), bad_steps=nbad, hold_rows=len(Xh), hold_acc=round(float((Lh.argmax(1) == yh).mean()), 4),
               hold_bacc=round(bacc(Lh, yh), 4), train_bacc=round(bacc(Lt, ytr), 4), classes=cls, minutes=round((time.time() - T0) / 60, 1))
    rep["train_recall"] = {c: round(float(np.mean(Lt.argmax(1)[ytr == k] == k)), 3) for k, c in enumerate(cls)}
    log(json.dumps(rep))
    np.save(f"{OUT}/train_logits.npy", Lt); tr[["id"]].to_csv(f"{OUT}/train_ids.csv", index=False)
    torch.save(lora_state(net), f"{OUT}/lora.pt"); json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
    log("saved", sorted(os.listdir(OUT)))
