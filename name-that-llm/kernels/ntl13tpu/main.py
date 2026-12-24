import importlib.util as _iu, subprocess as _sp, sys as _sy
_miss = [m for m in ("transformers", "safetensors", "tokenizers", "pyarrow", "pandas") if _iu.find_spec(m) is None]
print("missing in the image:", _miss, flush=True)
if _miss: _sp.run([_sy.executable, "-m", "pip", "install", "-q"] + _miss, check=True)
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

# ==== ours (yasunorim): ntl10 own Qwen3-4B LoRA reader, fine-tuned on the Open Pool v19 only (kaggle-notes #26, 12-19) ====
# Why: the 1.7B reader of ntl9 (kernels/ntl9/qlr_train.py) scored 0.543 alone and +0.103 on top of p18famev on the
# prompt-grouped OOF (tools/dbt_oof.py). Gate "+0.03 or more -> go to 4B" passed, so this is the same reader on Qwen3-4B-base.
# Same data, same rows (6,000 per model), same LoRA r16/alpha32 on all 7 projections, maxlen 256, global batch 16, 1 epoch.
# What is new here (own code): 4B is ~2.6x the compute of 1.7B (353 min on one T4), so one T4 would need ~15 h > the 12 h
# limit. This worker runs data-parallel on the two T4s of a "T4 x2" session (torchrun, one process per GPU, own gradient
# all-reduce of the LoRA/head grads only; no DDP wrapper, no peft), so ~6.5 h is expected. Safety nets:
#   - every step both ranks agree on (ok, stop) through one tiny all-reduce before the gradient all-reduce, so an OOM or a
#     non-finite loss on one rank skips the step on both instead of hanging the collective;
#   - on OOM the per-rank micro batch is halved and gradient accumulation doubled, so the global batch stays 16;
#   - the step count is set from the measured speed and QLR_BUDGET_H (default 11 h), and a deadline stops training in time
#     to predict and save;
#   - resume.pt (LoRA, head, optimizer, scaler, step) is saved every 500 steps; a second kernel that mounts this kernel's
#     output finds it (QLR_RESUME=1) and continues the same schedule from that step.
# TPU: torch_xla segfaults there; the JAX port of this trainer is kernels/ntl13tpu (12-22).
# train.csv is NOT used for fitting, so the reader's train.csv scores are out-of-sample (tools/dbt_oof.py reads them).
# Output (/kaggle/working/qlr): lora.pt (LoRA A/B + head, fp32), report.json, train_logits.npy, train_ids.csv, resume.pt.
import os, sys, time, glob, json, math, pickle, datetime
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
T0 = float(os.environ.get("QLR_T0", time.time()))
MAXLEN, PER, BS, LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 10**6, 16, 1e-4, 3e-4, 1.0, 0.03, 16, 32
BUDGET_S = float(os.environ.get("QLR_BUDGET_H", "11.0")) * 3600
IN = os.environ.get("QLR_IN", "/kaggle/input"); OUT = os.environ.get("QLR_OUT", "/kaggle/working/qlr")
TMP = os.environ.get("QLR_TMP", "/kaggle/tmp/qlr4"); SIZE = os.environ.get("QLR_SIZE", "4b")
SMOKE = int(os.environ.get("QLR_SMOKE", "0")); STOP_AFTER = int(os.environ.get("QLR_STOP_AFTER", "0")); CKPT_EVERY = int(os.environ.get("QLR_CKPT", "500"))
import numpy as np, pandas as pd, torch, torch.distributed as dist
FAMILY = {"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}
MEMBERS = [m for v in FAMILY.values() for m in v]
RANK = int(os.environ.get("RANK", "0")); WORLD = int(os.environ.get("WORLD_SIZE", "1")); LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
CUDA = torch.cuda.is_available()
DEV = torch.device(f"cuda:{LOCAL}") if CUDA else torch.device("cpu")
def log(*a, all_ranks=False):
    if RANK == 0 or all_ranks: print(f"[{time.time() - T0:7.0f}s r{RANK}]", *a, flush=True)

def find_base():
    if os.environ.get("QLR_BASE"): return os.environ["QLR_BASE"]
    c = sorted({os.path.dirname(p) for p in glob.glob(f"{IN}/**/config.json", recursive=True)
                if "qwen" in p.lower() and f"/{SIZE}-base/" in p.lower()}, key=len)
    assert c, f"no qwen3 {SIZE}-base under {IN}"; return c[0]

# ---- own LoRA (same as ntl9) ----------------------------------------------------------------------------------------------
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
class LoRA(torch.nn.Module):
    def __init__(self, base, r=R, alpha=ALPHA, p=0.05):
        super().__init__(); self.base = base; self.s = alpha / r; self.drop = torch.nn.Dropout(p)
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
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
def is_tr(n): return n.endswith(".A") or n.endswith(".B") or n.startswith("head.")
def lora_state(net): return {k: v.detach().float().cpu() for k, v in net.state_dict().items() if is_tr(k)}

# ---- data (rank 0 only; the others read the pickle) -----------------------------------------------------------------------
def prepare(BASE):
    from transformers import AutoTokenizer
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
    per = SMOKE or PER; p_all = p; keep = p.model.isin(MEMBERS).values; p = p[keep]; ish = ish[keep]
    fit = pd.concat([d.sample(min(per, len(d)), random_state=1) for _, d in p[~ish].groupby("model")])
    hold = pd.concat([d.sample(min(max(20, min(per, 6000) // 20), len(d)), random_state=1) for _, d in p[ish].groupby("model")])
    yf = np.searchsorted(cls, fit.model.values); yh = np.searchsorted(cls, hold.model.values); ytr = np.searchsorted(cls, tr.model.values)
    log("pool after filter", len(p), "fit", len(fit), "hold", len(hold), "per class", dict(zip(cls, np.bincount(yf, minlength=K).tolist())))
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    enc = lambda t: tok(list(t), truncation=True, max_length=MAXLEN)["input_ids"]
    order = np.concatenate([rs.permutation(len(fit)) for _ in range(int(math.ceil(EPOCHS)) + 1)])
    D = dict(cls=cls, Xf=enc(fit.text.values), Xh=enc(hold.text.values), Xt=enc(tr.text.values), yf=yf, yh=yh, ytr=ytr,
             tr_ids=tr.id.values, order=order, pad=int(tok.pad_token_id))
    log("tokenized", len(D["Xf"]), len(D["Xh"]), len(D["Xt"]))
    return D


# ==== ours (yasunorim): the same reader trained on a TPU v5e-8 in plain JAX (no flax/optax/torch_xla) ======================
# Data parallel: the frozen bf16 backbone (8 GB for 4B) is replicated on every chip, the global batch is sharded.
# Adapter files keep the torch names (bb.layers.N.self_attn.q_proj.A ...), so the T4 inference code reads them unchanged.
import functools
import jax, jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
TG = [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
      ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]
NORMS = ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]
SC = ALPHA / R; DROP = 0.05

def bf(t):                                        # torch tensor -> numpy bfloat16 (TPU) or float32 (CPU check)
    if os.environ.get("QLR_F32"): return t.float().numpy()
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(jnp.bfloat16)

def load_backbone(BASE):
    from safetensors import safe_open
    cfg = json.load(open(f"{BASE}/config.json")); nl = cfg["num_hidden_layers"]; where = {}
    for f in sorted(glob.glob(f"{BASE}/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys(): where[k] = f
    hs = {f: safe_open(f, "pt") for f in set(where.values())}
    pre = "model." if any(k.startswith("model.") for k in where) else ""
    get = lambda k: bf(hs[where[pre + k]].get_tensor(pre + k))
    lay = {m: np.stack([get(f"layers.{i}.{a}.{m}.weight") for i in range(nl)]) for a, m in TG}
    for k in NORMS: lay[k] = np.stack([get(f"layers.{i}.{k}.weight") for i in range(nl)])
    rt = cfg.get("rope_theta") or (cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}).get("rope_theta")
    c = dict(nl=nl, nh=cfg["num_attention_heads"], nkv=cfg["num_key_value_heads"], hd=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
             eps=cfg["rms_norm_eps"], theta=float(rt), d=cfg["hidden_size"])
    assert cfg["model_type"] == "qwen3" and not cfg.get("attention_bias") and not cfg.get("use_sliding_window"), cfg
    return c, dict(emb=get("embed_tokens.weight"), norm=get("norm.weight"), lay=lay)

CHUNK = int(os.environ.get("QLR_CHUNK", 16 * 2 ** 20))    # elements per transfer: 32 MB of bfloat16
def put_big(tree, sharding):
    """host -> every chip in small pieces, one after the other. The first run (12-23) sent whole arrays: mapping 755 MB of
    ordinary 4 KB pages for the TPU's DMA went over the host's limit (RESOURCE_EXHAUSTED in vfio), not over the chip's memory."""
    fill = jax.jit(lambda d, c, o: jax.lax.dynamic_update_slice(d, c, (o,)), donate_argnums=0)
    def one(x):
        if x.size <= CHUNK: y = jax.device_put(x, sharding); y.block_until_ready(); return y
        f = x.reshape(-1); d = jax.jit(lambda: jnp.zeros(f.size, x.dtype), out_shardings=sharding)()
        for o in range(0, f.size, CHUNK):
            d = fill(d, jax.device_put(f[o:o + CHUNK], sharding), jnp.int32(o)); d.block_until_ready()
        y = jax.jit(lambda v: v.reshape(x.shape), out_shardings=sharding, donate_argnums=0)(d); y.block_until_ready(); return y
    leaves, td = jax.tree.flatten(tree); return jax.tree.unflatten(td, [one(np.asarray(v)) for v in leaves])

def rms(x, w, eps):
    y = x.astype(jnp.float32); return (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + eps) * w.astype(jnp.float32)).astype(x.dtype)

def rope(L, c):
    f = 1.0 / (c["theta"] ** (np.arange(0, c["hd"], 2) / c["hd"])); a = np.outer(np.arange(L), f); a = np.concatenate([a, a], -1)
    return jnp.asarray(np.cos(a), jnp.float32), jnp.asarray(np.sin(a), jnp.float32)
def rot(x, cs, sn):
    h = x.shape[-1] // 2; y = x.astype(jnp.float32)
    return (y * cs + jnp.concatenate([-y[..., h:], y[..., :h]], -1) * sn).astype(x.dtype)

def forward(tr, fz, c, ids, mask, key=None):
    """tr: {"A": {m: [nl,r,in]}, "B": {m: [nl,out,r]}, "head": {"w","b"}}; key None = no dropout."""
    B, L = ids.shape; x = fz["emb"][ids]; dt = x.dtype; cs, sn = rope(L, c)
    ok = (jnp.tril(jnp.ones((L, L), bool))[None] & (mask[:, None, :] > 0))[:, None]
    ok = ok | jnp.eye(L, dtype=bool)[None, None]   # a padding row may attend to itself: no all-masked softmax
    def layer(x, t):
        w, A, Bm, k = t
        def lin(m, v, j):
            u = v
            if key is not None:
                u = v * jax.random.bernoulli(jax.random.fold_in(k, j), 1 - DROP, v.shape).astype(dt) / (1 - DROP)
            return v @ w[m].T + ((u @ A[m].astype(dt).T) @ Bm[m].astype(dt).T) * jnp.asarray(SC, dt)
        h = rms(x, w["input_layernorm"], c["eps"]); sh = lambda v, n: v.reshape(B, L, n, c["hd"])
        q = rms(sh(lin("q_proj", h, 0), c["nh"]), w["self_attn.q_norm"], c["eps"]).swapaxes(1, 2)
        kk = rms(sh(lin("k_proj", h, 1), c["nkv"]), w["self_attn.k_norm"], c["eps"]).swapaxes(1, 2)
        v = sh(lin("v_proj", h, 2), c["nkv"]).swapaxes(1, 2)
        q, kk = rot(q, cs, sn), rot(kk, cs, sn); rep = c["nh"] // c["nkv"]
        kk, v = jnp.repeat(kk, rep, 1), jnp.repeat(v, rep, 1)
        s = (q @ kk.swapaxes(-1, -2)).astype(jnp.float32) / math.sqrt(c["hd"])
        a = jax.nn.softmax(jnp.where(ok, s, -1e30), -1).astype(dt)
        x = x + lin("o_proj", (a @ v).swapaxes(1, 2).reshape(B, L, -1), 3)
        h = rms(x, w["post_attention_layernorm"], c["eps"])
        return x + lin("down_proj", jax.nn.silu(lin("gate_proj", h, 4)) * lin("up_proj", h, 5), 6), None
    ks = jax.random.split(key if key is not None else jax.random.PRNGKey(0), c["nl"])
    x, _ = jax.lax.scan(jax.checkpoint(layer), x, (fz["lay"], tr["A"], tr["B"], ks))
    x = rms(x, fz["norm"], c["eps"]).astype(jnp.float32); m = mask[..., None].astype(jnp.float32)
    v = (x * m).sum(1) / jnp.maximum(m.sum(1), 1.0)
    return v @ tr["head"]["w"].T + tr["head"]["b"]

def from_torch(sd, c):
    st = lambda s: {m: np.stack([sd[f"bb.layers.{i}.{a}.{m}.{s}"].float().numpy() for i in range(c["nl"])]) for a, m in TG}
    assert len(sd) == 2 * len(TG) * c["nl"] + 2, len(sd)
    return dict(A=st("A"), B=st("B"), head=dict(w=sd["head.weight"].float().numpy(), b=sd["head.bias"].float().numpy()))
def to_torch(tr, c):
    tr = jax.device_get(tr); f = lambda x: torch.from_numpy(np.array(x, np.float32))
    sd = {f"bb.layers.{i}.{a}.{m}.{s}": f(tr[s][m][i]) for s in "AB" for a, m in TG for i in range(c["nl"])}
    sd["head.weight"], sd["head.bias"] = f(tr["head"]["w"]), f(tr["head"]["b"]); return sd

def run(name, members, families, c, fz, BASE, mesh, budget_s):
    global MEMBERS
    t_run = time.time(); MEMBERS = members or MEMBERS_ALL; out = f"{OUT}_{name}"; os.makedirs(out, exist_ok=True)
    D = prepare(BASE); cls, Xf, Xh, Xt, yf, yh, ytr, order, PAD = (D[k] for k in ("cls", "Xf", "Xh", "Xt", "yf", "yh", "ytr", "order", "pad"))
    K = len(cls); fams = families or {"all": list(cls)}
    fm = np.full((K, K), -1e4, np.float32)
    for v in fams.values():
        ii = [cls.index(q) for q in v]
        for a_ in ii: fm[a_, ii] = 0.0
    cnt = np.bincount(yf, minlength=K); cw = (len(yf) / (K * np.maximum(cnt, 1))).astype(np.float32)
    ini = sorted(glob.glob(f"{IN}/**/qlr/lora.pt", recursive=True)); assert len(ini) == 1, ini
    repl, shard = NamedSharding(mesh, P()), NamedSharding(mesh, P("d"))
    tr = put_big(from_torch(torch.load(ini[0], map_location="cpu"), c), repl); log(name, "started from", ini[0])
    fmj, cwj = jax.device_put(fm, repl), jax.device_put(cw, repl)
    steps = max(1, int(EPOCHS * len(Xf) / BS)); steps = min(steps, STOP_AFTER) if STOP_AFTER else steps; warm = max(1, int(0.05 * steps))
    def lossfn(tr, fz, ids, mask, y, key):
        lp = jax.nn.log_softmax(forward(tr, fz, c, ids, mask, key) + fmj[y], -1); w = cwj[y]
        return -(w * lp[jnp.arange(len(y)), y]).sum() / w.sum()
    @jax.jit
    def step(tr, mo, ve, fz, s, ids, mask, y, lam):
        l, g = jax.value_and_grad(lossfn)(tr, fz, ids, mask, y, jax.random.fold_in(jax.random.PRNGKey(1), s))
        gn = jnp.sqrt(sum(jnp.sum(q * q) for q in jax.tree.leaves(g))); ok = jnp.isfinite(l) & jnp.isfinite(gn)
        g = jax.tree.map(lambda q: q * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g); t = s + 1.0       # AdamW as torch's defaults
        mo2 = jax.tree.map(lambda a, q: 0.9 * a + 0.1 * q, mo, g); ve2 = jax.tree.map(lambda a, q: 0.999 * a + 0.001 * q * q, ve, g)
        lr = dict(A=LR, B=LR, head=HLR)
        new = {k: jax.tree.map(lambda p, a, b: p * (1 - lam * lr[k] * 0.01) - lam * lr[k] * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8),
                               tr[k], mo2[k], ve2[k]) for k in tr}
        pick = lambda n, o: jax.tree.map(lambda a, b: jnp.where(ok, a, b), n, o)
        return pick(new, tr), pick(mo2, mo), pick(ve2, ve), l
    pj = jax.jit(lambda tr, fz, ids, mask: forward(tr, fz, c, ids, mask))
    def batch(X, idx, n):
        ids = np.full((n, MAXLEN), PAD, np.int32); m = np.zeros((n, MAXLEN), np.int32)
        for r_, i in enumerate(idx): ids[r_, :len(X[i])] = X[i]; m[r_, :len(X[i])] = 1
        return jax.device_put(ids, shard), jax.device_put(m, shard)
    def predict(X, n=int(os.environ.get("QLR_PBS", "64"))):
        o = np.zeros((len(X), K), np.float32)
        for s in range(0, len(X), n):
            ix = np.arange(s, min(len(X), s + n)); ids, m = batch(X, ix, n); o[ix] = np.asarray(pj(tr, fz, ids, m))[:len(ix)]
        return o
    def report(Lh, Lt):
        inside = {}
        for f, v in fams.items():
            r_ = []
            for L_, y_ in ((Lh, yh), (Lt, ytr)):
                pr = (L_ + fm[y_]).argmax(1); r_.append(round(float(np.mean([np.mean(pr[y_ == cls.index(q)] == cls.index(q)) for q in v])), 4))
            inside[f] = r_
        for f, v in FAMILY.items():               # gpt / gemini inside accuracy for every run, comparable with ntl12's 0.633 / 0.618
            ii = [cls.index(q) for q in v]; pr = np.array(ii)[Lt[:, ii].argmax(1)]
            inside["train_" + f] = round(float(np.mean([np.mean(pr[ytr == k] == k) for k in ii])), 4)
        pr = Lt.argmax(1); return inside, round(float(np.mean([np.mean(pr[ytr == k] == k) for k in range(K)])), 4)
    i0, b0 = report(predict(Xh), predict(Xt)); log(name, "BEFORE (the ntl10 adapter as loaded): inside", json.dumps(i0), "train_bacc", b0)
    mo = jax.tree.map(jnp.zeros_like, tr); ve = jax.tree.map(jnp.zeros_like, tr); run_ = None; nbad = 0; t0 = None; L_acc = []; done = 0
    for s in range(steps):
        idx = order[s * BS:(s + 1) * BS]; ids, m = batch(Xf, idx, BS); lam = min((s + 1) / warm, max(0.02, (steps - s) / max(1, steps - warm)))
        tr, mo, ve, l = step(tr, mo, ve, fz, jnp.float32(s), ids, m, jax.device_put(yf[idx].astype(np.int32), shard), jnp.float32(lam)); L_acc.append(l); done = s + 1
        if s == 2: jax.block_until_ready(l); t0 = time.time()
        if s % 200 == 199 or done == steps:
            v = np.array(jax.device_get(L_acc), np.float64); L_acc = []; nbad += int((~np.isfinite(v)).sum()); v = v[np.isfinite(v)]
            log(name, f"step {done}/{steps} loss {v.mean() if len(v) else float('nan'):.4f} bad {nbad} {(time.time() - (t0 or time.time())) / max(1, s - 2):.3f} s/step")
            assert nbad < 200, "too many non-finite steps"
            if s % 2000 == 1999: torch.save(to_torch(tr, c), f"{out}/lora.pt")
            if time.time() - t_run > budget_s: log(name, "budget reached at step", done); break
    torch.save(to_torch(tr, c), f"{out}/lora.pt"); Lh, Lt = predict(Xh), predict(Xt); i1, b1 = report(Lh, Lt)
    rep = dict(run=name, base=BASE, fit_rows=len(Xf), steps=done, steps_planned=steps, bs=BS, lr=LR, bad_steps=nbad, hold_rows=len(Xh),
               nonfinite_logits=int((~np.isfinite(Lt)).sum() + (~np.isfinite(Lh)).sum()), inside_hold_train=i1, train_bacc=b1, before=dict(inside=i0, train_bacc=b0),
               classes=list(cls), devices=len(mesh.devices), minutes=round((time.time() - t_run) / 60, 1))
    log(json.dumps(rep)); json.dump(rep, open(f"{out}/report.json", "w"), indent=1)
    np.save(f"{out}/train_logits.npy", Lt); np.save(f"{out}/hold_logits.npy", Lh); np.save(f"{out}/hold_y.npy", yh); pd.DataFrame({"id": D["tr_ids"]}).to_csv(f"{out}/train_ids.csv", index=False)

def main_jax():
    log("jax", jax.__version__, jax.devices()[:2], len(jax.devices())); assert os.environ.get("QLR_F32") or jax.default_backend() == "tpu", jax.default_backend()
    global MEMBERS_ALL
    trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)) or sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))
    MEMBERS_ALL = sorted(pd.read_csv(trf[0]).model.unique()); BASE = find_base(); log("base", BASE)
    mesh = Mesh(np.array(jax.devices()), ("d",)); assert BS % len(jax.devices()) == 0
    c, fz = load_backbone(BASE); fz = put_big(fz, NamedSharding(mesh, P())); log("backbone on", len(jax.devices()), "devices", c)
    fam = dict(FAMILY)
    run("fam", [m for v in fam.values() for m in v], fam, c, fz, BASE, mesh, 3.5 * 3600)      # ntl13 as designed: loss inside gpt / gemini-flash
    run("all18", None, None, c, fz, BASE, mesh, 4.0 * 3600)                                    # every usable pool row of all 18 models, plain 18-way loss
if __name__ == "__main__":
    main_jax()
