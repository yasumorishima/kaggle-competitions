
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
