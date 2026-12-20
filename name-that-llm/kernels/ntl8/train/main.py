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

# ==== ours (yasunorim): ntl8 own DeBERTa-v3 reader, fine-tuned on the Open Pool v19 only (kaggle-notes #26, 12-12) ====
# Runs on a Kaggle TPU v5e-8 session, on the host's CPUs (torch CPU + HF transformers; the TPU image has no keras and its
# torch_xla segfaults, so the accelerator itself is not used). Internet is on only to fetch the pretrained weights.
# Data: the Open Pool v19 prefix (fingerprinted, the same pin as ntl6/ntl7), text + model label only, minus every row on or
# near a train prompt or passage (the filter of ours_famev.load_pool_v19). train.csv is NOT used for fitting, so the
# reader's scores on train.csv are an honest out-of-sample check (same footing as the pool 18-class reader P18).
# Output (/kaggle/working/dbt): backbone + head + tokenizer for the CPU submission kernel, train_logits.npy (+ ids),
# report.json (pool hold-out and train balanced accuracy, speed, steps).
import os, sys, time, glob, json, math, subprocess, hashlib
T0 = time.time()
MODEL = os.environ.get("DBT_MODEL", "microsoft/deberta-v3-base")
MAXLEN, PER, BS, LR, EPOCHS, HOLD = 256, 6000, 32, 3e-5, 1.0, 0.03
BUDGET_S = float(os.environ.get("DBT_BUDGET_H", "7.0")) * 3600      # the session limit is 9 h; train stops in time to predict
IN = os.environ.get("DBT_IN", "/kaggle/input"); OUT = os.environ.get("DBT_OUT", "/kaggle/working/dbt")
SMOKE = int(os.environ.get("DBT_SMOKE", "0"))                        # >0: tiny local run (rows per class)
os.makedirs(OUT, exist_ok=True)
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); log("$", cmd[:120], "rc", r.returncode)
    if r.returncode: print((r.stdout + r.stderr)[-3000:], flush=True)
    return r.returncode
try:
    import transformers, sentencepiece  # noqa: F401
except Exception:
    sh(f"{sys.executable} -m pip install -q transformers sentencepiece safetensors")
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel, AutoConfig
log("python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "cpus", os.cpu_count())

# ---- data -------------------------------------------------------------------------------------------------------------
pf = sorted(glob.glob(f"{IN}/**/ntl_open_pool.parquet", recursive=True)); assert pf, "no ntl_open_pool.parquet"
p = pd.read_parquet(pf[0], columns=_COLS)
assert len(p) >= N_V19; p = p.iloc[:N_V19]
if not SMOKE:
    sha = _ordered_sha(p); assert sha == PREFIX_SHA, f"pool prefix differs from v19 ({sha[:12]})"
p = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
      & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300)].reset_index(drop=True)
trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)) or sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))
assert trf, "no train.csv"; log("train.csv", trf[0]); tr = pd.read_csv(trf[0]); cls = sorted(tr.model.unique()); K = len(cls); assert K == 18, K
p = p[p.model.isin(cls)]
ug = np.array(sorted(p.prompt_group.astype(str).unique())); rs = np.random.RandomState(0)
hold_g = set(rs.choice(ug, max(1, int(HOLD * len(ug))), replace=False))
ish = p.prompt_group.astype(str).isin(hold_g).values
per = SMOKE or PER
fit = pd.concat([d.sample(min(per, len(d)), random_state=1) for _, d in p[~ish].groupby("model")])
hold = pd.concat([d.sample(min(max(20, per // 20), len(d)), random_state=1) for _, d in p[ish].groupby("model")])
yf = np.searchsorted(cls, fit.model.values); yh = np.searchsorted(cls, hold.model.values); ytr = np.searchsorted(cls, tr.model.values)
cnt = np.bincount(yf, minlength=K); cw = torch.tensor(len(yf) / (K * np.maximum(cnt, 1)), dtype=torch.float32)
log("pool after filter", len(p), "fit", len(fit), "hold", len(hold), "per class", dict(zip(cls, cnt.tolist())))

# ---- model ------------------------------------------------------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL)
class Reader(torch.nn.Module):
    def __init__(self, bb):
        super().__init__(); self.bb = bb; self.drop = torch.nn.Dropout(0.1); self.head = torch.nn.Linear(bb.config.hidden_size, K)
    def forward(self, ids, mask):
        h = self.bb(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype); v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(self.drop(v))
if SMOKE and os.environ.get("DBT_TINY"):
    cfg = AutoConfig.from_pretrained(MODEL); cfg.num_hidden_layers = 2; cfg.hidden_size = 64; cfg.intermediate_size = 128
    cfg.num_attention_heads = 2; bb = AutoModel.from_config(cfg)
else:
    bb = AutoModel.from_pretrained(MODEL, dtype=torch.float32)
bb = bb.float()   # 12-18: transformers 5.x loads the checkpoint dtype (fp16) by default -> run 1 died "Half and Float"
net = Reader(bb)
def enc(texts):
    e = tok(list(texts), truncation=True, max_length=MAXLEN)
    return e["input_ids"]
Xf = enc(fit.text.values); Xh = enc(hold.text.values); Xt = enc(tr.text.values); log("tokenized")
def batch(X, idx):
    L = max(len(X[i]) for i in idx); ids = np.full((len(idx), L), tok.pad_token_id, np.int64); m = np.zeros((len(idx), L), np.int64)
    for r, i in enumerate(idx): ids[r, :len(X[i])] = X[i]; m[r, :len(X[i])] = 1
    return torch.from_numpy(ids), torch.from_numpy(m)
def predict(X, bs=64):
    net.eval(); order = np.argsort([len(x) for x in X]); out = np.zeros((len(X), K), np.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=USE_BF16):
        for s in range(0, len(X), bs):
            idx = order[s:s + bs]; ids, m = batch(X, idx); out[idx] = net(ids, m).float().numpy()
    net.train(); return out
def bacc(lg, y): pr = lg.argmax(1); return float(np.mean([np.mean(pr[y == k] == k) for k in range(K) if (y == k).any()]))

# ---- speed test: threads and bf16 autocast ------------------------------------------------------------------------------
lossf = torch.nn.CrossEntropyLoss(weight=cw)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
order = rs.permutation(len(Xf))
def step(idx, bf16):
    ids, m = batch(Xf, idx)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        lg = net(ids, m)
    loss = lossf(lg.float(), torch.from_numpy(yf[idx]))
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return float(loss)
ncpu = int(os.environ.get("DBT_THREADS", os.cpu_count() or 4)); best = None
for th in sorted({ncpu, max(1, ncpu // 2), max(1, ncpu // 4)}, reverse=True):
    torch.set_num_threads(th)
    for bf in (False, True):
        try:
            for g_ in opt.param_groups: g_["lr"] = 0.0          # timing only: no update
            step(order[:BS], bf); t = time.time()
            for j in range(2): l = step(order[(j + 1) * BS:(j + 2) * BS], bf)
            dt = (time.time() - t) / 2; ok = math.isfinite(l); log(f"speed threads {th} bf16 {bf}: {dt:.2f} s/step loss {l:.3f}")
            if ok and (best is None or dt < best[0]): best = (dt, th, bf)
        except Exception as e:
            log("speed test failed", th, bf, repr(e))
assert best, "no working setting"
SPS, TH, USE_BF16 = best; torch.set_num_threads(TH); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
planned = int(EPOCHS * len(Xf) / BS)
pred_s = SPS / 3 * (len(Xf) * 0 + len(Xh) + len(Xt)) / BS * 1.5 + 600
avail = BUDGET_S - (time.time() - T0) - pred_s
steps = max(10, min(planned, int(avail / SPS))); warm = max(1, int(0.06 * steps))
log(f"setting threads {TH} bf16 {USE_BF16} {SPS:.2f} s/step; planned {planned} steps, budget allows {int(avail / SPS)}, running {steps}")
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))

# ---- train --------------------------------------------------------------------------------------------------------------
net.train(); run = 0.0; t0 = time.time(); order = np.concatenate([rs.permutation(len(Xf)) for _ in range(int(math.ceil(EPOCHS)) + 1)])
deadline = T0 + BUDGET_S - pred_s
for s in range(steps):
    run = 0.98 * run + 0.02 * step(order[s * BS:(s + 1) * BS], USE_BF16) if s else step(order[:BS], USE_BF16); sched.step()
    if s % 100 == 0 or s == steps - 1:
        log(f"step {s + 1}/{steps} loss {run:.3f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / (s + 1):.2f} s/step")
    if time.time() > deadline:
        log("deadline reached at step", s + 1); steps = s + 1; break

# ---- predict, save --------------------------------------------------------------------------------------------------------
Lh = predict(Xh); Lt = predict(Xt)
rep = dict(model=MODEL, maxlen=MAXLEN, fit_rows=len(Xf), steps=steps, bs=BS, threads=TH, bf16=USE_BF16, s_per_step=round(SPS, 3),
           hold_rows=len(Xh), hold_acc=round(float((Lh.argmax(1) == yh).mean()), 4), hold_bacc=round(bacc(Lh, yh), 4),
           train_bacc=round(bacc(Lt, ytr), 4), classes=cls, minutes=round((time.time() - T0) / 60, 1))
rec = {c: round(float(np.mean(Lt.argmax(1)[ytr == k] == k)), 3) for k, c in enumerate(cls)}; rep["train_recall"] = rec
log(json.dumps(rep))
np.save(f"{OUT}/train_logits.npy", Lt); tr[["id"]].to_csv(f"{OUT}/train_ids.csv", index=False)
net.bb.to(torch.bfloat16).save_pretrained(f"{OUT}/backbone", safe_serialization=True); tok.save_pretrained(f"{OUT}/backbone")
torch.save({k: v.float() for k, v in net.head.state_dict().items()}, f"{OUT}/head.pt")
json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1); log("saved", sorted(os.listdir(OUT)))
