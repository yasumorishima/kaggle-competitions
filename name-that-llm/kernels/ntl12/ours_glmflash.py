# ntl12 (yasunorim, kaggle-notes #26, 12-19): own streaming scorer of token log-probabilities under GLM-5.3-Flash itself.
# Own code (100 %): the int4-g64 dequantisation, the layer-by-layer streaming (weights of ONE layer on the GPU at a time,
# hidden streams of all rows kept on the CPU in bf16), the MoE forward (only the routed experts are dequantised, per batch),
# the hyper-connection mixing, the chunked Kimi-delta linear attention, the NoPE MLA attention and the per-token summaries.
# Parts (not code): the GLM-5.3-Flash weights (Z.ai, MIT) as the per-layer int4 store l1ghtsource/glm53-flash-int4-g64-p1..p3
# (MIT, "ntl-int4-g64": experts packed two 4-bit values a byte, fp16 scale and uint8 zero point per 64 inputs; every other
# tensor fp16/fp32/bf16). The layer equations follow the published GLM-5.3-Flash architecture (config.json; the
# Apache-2.0 transformers description of glm5_next was read, not copied or run). The user-turn prefix idea for scoring a
# passage as an answer is public (prvsiyan / estopadilla; cited in the memo).
#   score_rows(texts, store_root, log, orders=(0,), max_text=384) -> dict(order -> (feats (N, F), per-token arrays))
import os, time, json, glob, math, threading, queue
import numpy as np

PREFIX = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about {n} words, with no title or headings.<|assistant|><think></think>"
FEATS = ["n_tok", "lp_mean", "lp_std", "lp_q05", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "lp_min", "ent_mean", "ent_std",
         "surprise_mean", "z_mean", "logrank_mean", "top1", "top5", "top20", "rank_ge100", "lp_mean_first", "lp_mean_second"]


STORE_KEY = {"flash": "glm53-flash-int4-g64", "glm53": "glm53-int4-g64"}   # dataset slugs of the two stores


def find_store(root, key=None):
    """layer index -> file, plus top.safetensors / config.json / tokenizer.json (the dataset parts mount side by side).
    key: only paths containing it (both stores can be attached to one kernel)."""
    ok = lambda p: key is None or key in p
    lay = {}
    for p in glob.glob(f"{root}/**/layer_*.safetensors", recursive=True):
        b = os.path.basename(p)[6:-12]
        if b.isdigit() and ok(p): lay.setdefault(int(b), p)
    one = lambda n: (sorted([p for p in glob.glob(f"{root}/**/{n}", recursive=True) if ok(p)], key=len) or [None])[0]
    return lay, one("top.safetensors"), one("config.json"), one("tokenizer.json")


def load_cfg(path):
    """GLM-5.3-Flash (glm5_next: mHC streams, KDA linear + NoPE MLA, swiglu clamp) or GLM-5.3 (glm_moe_dsa: plain residual,
    MLA with interleaved RoPE on 64 dims, no clamp, q/kv latent norms with eps 1e-6)."""
    c = json.load(open(path)); t = c.get("text_config", c)
    flash = t.get("model_type", "").startswith("glm5_next")
    la = t.get("linear_attn_config", {}) if flash else {}
    L = t["num_hidden_layers"]
    return dict(flash=flash, D=t["hidden_size"], L=L, hc=t["hc_mult"] if flash else 1, hc_iters=t.get("hc_sinkhorn_iters", 0),
                hc_eps=t.get("hc_eps", 0.0), eps=t["rms_norm_eps"], lat_eps=t["rms_norm_eps"] if flash else 1e-6,
                types=t["layer_types"] if flash else ["mla"] * L, mlp=t["mlp_layer_types"], E=t["n_routed_experts"],
                topk=t["num_experts_per_tok"], rsf=t["routed_scaling_factor"], norm_topk=t["norm_topk_prob"],
                lim=t.get("swiglu_limit") if flash else None, lh=la.get("num_heads"), ld=la.get("head_dim"), lb=la.get("gate_lower_bound"),
                H=t["num_attention_heads"], qk=t["qk_nope_head_dim"] + t["qk_rope_head_dim"], nope=t["qk_nope_head_dim"],
                vd=t["v_head_dim"], kvr=t["kv_lora_rank"], rope=t["qk_rope_head_dim"],
                theta=(t.get("rope_parameters") or {}).get("rope_theta", t.get("rope_theta", 10000.0)), idx_topk=t["index_topk"], V=t["vocab_size"])


# ---------------------------------------------------------------- math (own)
def rms(x, w, eps):
    xf = x.float(); y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w.float()


def dequant(q, s, z, order):
    """q (..., O, I/2) uint8, s (..., O, I/64) fp16, z (..., O, I/64) uint8 -> (..., O, I) fp16. order 0: low nibble first."""
    lo, hi = q & 15, q >> 4
    a, b = (lo, hi) if order == 0 else (hi, lo)
    w = torch.stack((a, b), -1).flatten(-2).half()
    sh = w.shape; g = s.shape[-1]
    w = (w.view(*sh[:-1], g, sh[-1] // g) - z.half().unsqueeze(-1)) * s.half().unsqueeze(-1)
    return w.view(sh)


def hc_pre(x, p, pre, C):
    """x (T, hc, D) fp32 -> post (T, hc), comb (T, hc, hc), collapsed (T, D)."""
    T, n = x.shape[0], C["hc"]
    f = rms(x.reshape(T, -1), None, C["eps"]) @ p[pre + ".fn"].float().t()
    pw, qw, cw = f.split([n, n, n * n], -1)
    pb, qb, cb = p[pre + ".base"].float().split([n, n, n * n])
    s0, s1, s2 = p[pre + ".scale"].float().unbind(0)
    pre_g = torch.sigmoid(pw * s0 + pb) + C["hc_eps"]
    post = 2 * torch.sigmoid(qw * s1 + qb)
    comb = torch.softmax(cw.view(T, n, n) * s2 + cb.view(n, n), -1) + C["hc_eps"]
    comb = comb / (comb.sum(-2, keepdim=True) + C["hc_eps"])
    for _ in range(C["hc_iters"] - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + C["hc_eps"])
        comb = comb / (comb.sum(-2, keepdim=True) + C["hc_eps"])
    return post, comb, (pre_g.unsqueeze(-1) * x).sum(1)


def hc_post(y, post, comb, res):
    return post.unsqueeze(-1) * y.float().unsqueeze(1) + torch.matmul(comb.transpose(-1, -2), res)


def lin(x, w):
    return torch.nn.functional.linear(x.to(w.dtype), w)


def mlp(x, p, pre, lim):
    g = lin(x, p[pre + ".gate_proj.weight"]); u = lin(x, p[pre + ".up_proj.weight"])
    if lim is not None: g, u = g.clamp(max=lim), u.clamp(-lim, lim)
    return lin(torch.nn.functional.silu(g) * u, p[pre + ".down_proj.weight"])


def kda_chunk(q, k, v, g, beta, C_=16):
    """Gated delta rule with a per-key-dim decay (Kimi delta attention), own chunked form.
    q, k, v (B, L, H, K|V) fp32 (q, k already l2-normalised, q scaled), g (B, L, H, K) log decay (<= 0), beta (B, L, H).
    S_t = diag(e^g_t) S_{t-1} + k_t d_t^T,  d_t = beta_t (v_t - (diag(e^g_t) S_{t-1})^T k_t),  o_t = S_t^T q_t."""
    B, L, H, K = k.shape; Vd = v.shape[-1]
    pad = (-L) % C_
    if pad:
        P = lambda t: torch.nn.functional.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) if t.dim() == 3 else torch.nn.functional.pad(t, (0, 0, 0, 0, 0, pad))
        q, k, v, g = [torch.nn.functional.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, g)]
        beta = torch.nn.functional.pad(beta, (0, 0, 0, pad))
    n = (L + pad) // C_
    r = lambda t: t.view(B, n, C_, H, -1).permute(0, 3, 1, 2, 4)   # (B, H, n, C, *)
    q, k, v, g = r(q), r(k), r(v), r(g); beta = beta.view(B, n, C_, H).permute(0, 3, 1, 2)
    G = g.cumsum(-2)                                                   # within-chunk cumulative log decay
    tri_s = torch.tril(torch.ones(C_, C_, dtype=torch.bool, device=q.device), -1)
    tri_i = torch.tril(torch.ones(C_, C_, dtype=torch.bool, device=q.device), 0)
    S = torch.zeros(B, H, K, Vd, dtype=torch.float32, device=q.device)
    out = torch.empty(B, H, n, C_, Vd, dtype=torch.float32, device=q.device)
    eye = torch.eye(C_, device=q.device)
    for c in range(n):
        Gc, kc, qc, vc, bc = G[:, :, c], k[:, :, c], q[:, :, c], v[:, :, c], beta[:, :, c]
        Dm = Gc.unsqueeze(-2) - Gc.unsqueeze(-3)                       # (B,H,C_t,C_j,K) = G_t - G_j
        Dm = Dm.masked_fill(~tri_i[..., None], float("-inf")).exp()
        KK = torch.einsum("bhtd,bhjd,bhtjd->bhtj", kc, kc, Dm).masked_fill(~tri_s, 0.0)
        QK = torch.einsum("bhtd,bhjd,bhtjd->bhtj", qc, kc, Dm)          # includes j == t
        A = eye + bc.unsqueeze(-1) * KK
        eG = Gc.exp()
        rhs = bc.unsqueeze(-1) * (vc - torch.matmul(kc * eG, S))
        Dl = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)   # (B,H,C,V)
        out[:, :, c] = torch.matmul(qc * eG, S) + torch.matmul(QK, Dl)
        GL = Gc[:, :, -1:]                                               # (B,H,1,K)
        S = S * GL.transpose(-1, -2).exp() + torch.matmul((kc * (GL - Gc).exp()).transpose(-1, -2), Dl)
    return out.permute(0, 2, 3, 1, 4).reshape(B, n * C_, H, Vd)[:, :L]


def kda_recurrent(q, k, v, g, beta):
    """reference recurrence for the self-test"""
    B, L, H, K = k.shape; S = torch.zeros(B, H, K, v.shape[-1], dtype=torch.float32, device=q.device); o = []
    for t in range(L):
        S = S * g[:, t].exp().unsqueeze(-1)
        d = (v[:, t] - (S * k[:, t].unsqueeze(-1)).sum(-2)) * beta[:, t].unsqueeze(-1)
        S = S + k[:, t].unsqueeze(-1) * d.unsqueeze(-2); o.append((S * q[:, t].unsqueeze(-1)).sum(-2))
    return torch.stack(o, 1)


def l2n(x, eps=1e-6):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


def linear_attn(x, p, C):
    """x (B, L, D) normalised block input -> (B, L, D)."""
    B, L, D = x.shape; Hh, Kd = C["lh"], C["ld"]; a = "self_attn."
    qkv = torch.cat([lin(x, p[a + "q_proj.weight"]), lin(x, p[a + "k_proj.weight"]), lin(x, p[a + "v_proj.weight"])], -1)
    w = p[a + "conv1d.weight"].float()                                   # (3*H*K, 1, 4) depthwise causal
    qkv = torch.nn.functional.conv1d(qkv.float().transpose(1, 2), w, padding=w.shape[-1] - 1, groups=w.shape[0])[..., :L]
    qkv = torch.nn.functional.silu(qkv).transpose(1, 2)
    q, k, v = qkv.split(Hh * Kd, -1)
    q, k, v = q.view(B, L, Hh, Kd), k.view(B, L, Hh, Kd), v.view(B, L, Hh, Kd)
    f = lin(lin(x, p[a + "forget_gate.f_a_proj.weight"]), p[a + "forget_gate.f_b_proj.weight"]).float()
    f = (f + p[a + "forget_gate.dt_bias"].float()).view(B, L, Hh, Kd)
    dr = p[a + "forget_gate.A_log"].float().exp().view(1, 1, Hh, 1)
    if C["lb"] is not None: g = C["lb"] * torch.sigmoid(dr * f)
    else: g = -dr * torch.nn.functional.softplus(f)
    beta = torch.sigmoid(lin(x, p[a + "b_proj.weight"]).float())
    o = kda_chunk(l2n(q) / math.sqrt(Kd), l2n(k), v, g, beta)
    gate = lin(lin(x, p[a + "g_a_proj.weight"]), p[a + "g_b_proj.weight"]).float().view(B, L, Hh, Kd)
    o = rms(o, p[a + "o_norm.weight"], C["eps"]) * torch.sigmoid(gate)
    return lin(o.reshape(B, L, Hh * Kd).half(), p[a + "o_proj.weight"])


def mla_attn(x, p, C):
    """MLA (Flash: NoPE; GLM-5.3: 64 interleaved RoPE dims). Rows are short (< index_topk tokens), so the DSA indexer keeps
    every causal token = full causal attention. Rows are right-padded, so positions are 0..L-1 for every row."""
    B, L, D = x.shape; a = "self_attn."; Hn, qk, vd, nope, rd = C["H"], C["qk"], C["vd"], C["nope"], C["rope"]
    assert L <= C["idx_topk"]
    qr = rms(lin(x, p[a + "q_a_proj.weight"]), p[a + "q_a_layernorm.weight"], C["lat_eps"])
    q = lin(qr, p[a + "q_b_proj.weight"]).view(B, L, Hn, qk).transpose(1, 2)
    ckv = lin(x, p[a + "kv_a_proj_with_mqa.weight"])
    kv = rms(ckv[..., :C["kvr"]], p[a + "kv_a_layernorm.weight"], C["lat_eps"])
    kv = lin(kv, p[a + "kv_b_proj.weight"]).view(B, L, Hn, nope + vd).transpose(1, 2)
    kk, vv = kv[..., :nope], kv[..., nope:]
    if rd:
        inv = 1.0 / (C["theta"] ** (torch.arange(0, rd, 2, device=x.device, dtype=torch.float32) / rd))
        ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * inv[None]      # (L, rd/2)
        cs, sn = ang.cos(), ang.sin()
        def rot(t):   # interleaved pairs (x0, x1), (x2, x3) ... -> [x_even*cos - x_odd*sin, x_odd*cos + x_even*sin]
            t = t.float(); e, o = t[..., 0::2], t[..., 1::2]
            return torch.cat([e * cs - o * sn, o * cs + e * sn], -1)
        qn, qrot = q[..., :nope], rot(q[..., nope:])
        krot = rot(ckv[..., C["kvr"]:].view(B, 1, L, rd)).expand(B, Hn, L, rd)
        q = torch.cat([qn.float(), qrot], -1); kk = torch.cat([kk.float(), krot], -1)
    o = torch.nn.functional.scaled_dot_product_attention(q.half(), kk.half(), vv.half(), is_causal=True, scale=qk ** -0.5)
    return lin(o.transpose(1, 2).reshape(B, L, Hn * vd), p[a + "o_proj.weight"])


def moe(x, p, C, order):
    lim = C["lim"]
    """x (T, D) -> (T, D). Router in fp32 (sigmoid, bias for the choice, top-k, renormalise, scale); routed experts are
    dequantised one at a time, only when some token chose them; plus the shared expert."""
    T, D = x.shape; m = "mlp."
    s = torch.sigmoid(x.float() @ p[m + "gate.weight"].float().t())
    idx = torch.topk(s + p[m + "gate.e_score_correction_bias"].float(), C["topk"], -1).indices
    w = s.gather(1, idx)
    if C["norm_topk"]: w = w / (w.sum(-1, keepdim=True) + 1e-20)
    w = w * C["rsf"]
    out = torch.zeros(T, D, dtype=torch.float32, device=x.device)
    fe = idx.flatten(); order_ = torch.argsort(fe); cnt = torch.bincount(fe, minlength=C["E"]).tolist()
    tok = (order_ // C["topk"]); ww = w.flatten()[order_]
    xh = x.half(); st = 0
    gq, gs, gz = p[m + "experts.gate_up_proj::q"], p[m + "experts.gate_up_proj::scale"], p[m + "experts.gate_up_proj::zp"]
    dq, ds, dz = p[m + "experts.down_proj::q"], p[m + "experts.down_proj::scale"], p[m + "experts.down_proj::zp"]
    for e, c in enumerate(cnt):
        if c == 0: continue
        ti = tok[st:st + c]; we = ww[st:st + c]; st += c
        gu = torch.nn.functional.linear(xh[ti], dequant(gq[e], gs[e], gz[e], order))
        gg, uu = gu.chunk(2, -1)
        if lim is not None: gg, uu = gg.clamp(max=lim), uu.clamp(-lim, lim)
        hdn = torch.nn.functional.silu(gg) * uu
        y = torch.nn.functional.linear(hdn, dequant(dq[e], ds[e], dz[e], order))
        out.index_add_(0, ti, y.float() * we.unsqueeze(-1))
    return out + mlp(x, p, m + "shared_experts", lim).float()


def attn_half(h, p, li, C):
    """h (B, L, hc, D) fp32 -> (state after attention (T, hc, D) fp32, ffn input (T, D), context for ffn_finish)"""
    B, L, n, D = h.shape
    if not C["flash"]:
        hf = h.view(B * L, D)
        hf = hf + mla_attn(rms(hf, p["input_layernorm.weight"], C["eps"]).view(B, L, D), p, C).reshape(B * L, D).float()
        return hf, rms(hf, p["post_attention_layernorm.weight"], C["eps"]), None
    hf = h.view(B * L, n, D)
    post, comb, xc = hc_pre(hf, p, "attn_hc", C)
    xn = rms(xc, p["input_layernorm.weight"], C["eps"]).view(B, L, D)
    y = linear_attn(xn, p, C) if C["types"][li] == "linear_attention" else mla_attn(xn, p, C)
    hf = hc_post(y.reshape(B * L, D), post, comb, hf)
    post, comb, xc = hc_pre(hf, p, "ffn_hc", C)
    return hf, rms(xc, p["post_attention_layernorm.weight"], C["eps"]), (post, comb)


def ffn(xn, p, li, C, order):
    return moe(xn, p, C, order) if C["mlp"][li] == "sparse" else mlp(xn, p, "mlp", C["lim"]).float()


def ffn_finish(hf, y, ctx, shape):
    return (hf + y if ctx is None else hc_post(y, ctx[0], ctx[1], hf)).view(*shape)


def layer_fwd(h, p, li, C, order):
    """h (B, L, hc, D) fp32 -> same (hc = 1 for GLM-5.3: plain pre-norm residual)."""
    hf, xn, ctx = attn_half(h, p, li, C)
    return ffn_finish(hf, ffn(xn, p, li, C, order), ctx, h.shape)


def summarise(lp, ent, rk, ev2):
    n = len(lp)
    if n == 0: return [0.0] + [np.nan] * (len(FEATS) - 1)
    var = np.maximum(ev2 - ent ** 2, 1e-6); z = (lp + ent) / np.sqrt(var); h = n // 2
    q = np.quantile(lp, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9])
    return [float(n), lp.mean(), lp.std(), *q, lp.min(), ent.mean(), ent.std(), (-lp - ent).mean(), z.mean(), np.log1p(rk).mean(),
            (rk == 0).mean(), (rk < 5).mean(), (rk < 20).mean(), (rk >= 100).mean(), lp[:max(h, 1)].mean(), lp[h:].mean() if n > 1 else lp.mean()]


# ---------------------------------------------------------------- driver (own)
def _run_threads(fn, n):
    """run fn(gi) for gi < n in threads; re-raise the first worker exception (a silent worker failure would leave stale rows)"""
    errs = []
    def wrap(gi):
        try: fn(gi)
        except BaseException as e: errs.append(e)
    ths = [threading.Thread(target=wrap, args=(gi,)) for gi in range(n)]
    [t.start() for t in ths]; [t.join() for t in ths]
    if errs: raise errs[0]


READ_THREADS, READ_CHUNK = 16, 16 << 20


def _read_layer(path):
    """One safetensors file into RAM: READ_THREADS threads, each with its own file handle, each reading its own contiguous part
    in order. /kaggle/input is gcsfuse, which prefetches per handle and only while the handle is read in order (read test of
    12-22: 16 handles about 1,000 MB/s, one handle in order 280, scattered reads on one shared handle 3)."""
    import struct
    from concurrent.futures import ThreadPoolExecutor
    size = os.path.getsize(path); buf = torch.empty(size, dtype=torch.uint8); mv = memoryview(buf.numpy())
    def part(i):
        o, end = size * i // READ_THREADS, size * (i + 1) // READ_THREADS
        with open(path, "rb", buffering=0) as f:
            f.seek(o)
            while o < end:
                n = f.readinto(mv[o:min(o + READ_CHUNK, end)])
                if not n: raise IOError(f"short read {path} at {o}")
                o += n
    with ThreadPoolExecutor(READ_THREADS) as ex: list(ex.map(part, range(READ_THREADS)))
    hl = struct.unpack("<Q", bytes(mv[:8]))[0]; hdr = json.loads(bytes(mv[8:8 + hl])); base = 8 + hl
    DT = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "U8": torch.uint8, "I8": torch.int8,
          "I16": torch.int16, "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool}
    d = {}
    for k, v in hdr.items():
        if k == "__metadata__": continue
        x, y = v["data_offsets"]; t = buf[base + x:base + y]
        if t.numel() and t.data_ptr() % DT[v["dtype"]].itemsize: t = t.clone()
        d[k] = t.view(DT[v["dtype"]]).view(v["shape"])
    return d


def score_rows(texts, root, log=print, orders=(0,), max_text=384, tok_budget=6144, max_pass_tokens=300_000, ngpu=None, key=None, group_tok=0, max_layers=None, deadline=None):
    """group_tok > 0: the ffn of several batches (<= group_tok tokens) runs in one call, so every routed expert is
    dequantised once per group instead of once per batch. max_layers: stop early (timing only, scores are meaningless).
    deadline: time.time() value; once 4 layers are timed, raises TimeoutError as soon as the projected end is later."""
    global torch
    import torch
    from tokenizers import Tokenizer
    t0 = time.time()
    lay, topf, cfgf, tokf = find_store(root, key); C = load_cfg(cfgf)
    assert sorted(lay) == list(range(C["L"])), f"layers found {len(lay)} of {C['L']}"
    if max_layers: C["L"] = min(C["L"], max_layers)
    tk = Tokenizer.from_file(tokf)
    if hasattr(tk, "encode"): enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    else:   # tokenizers >= 1.0 dropped Tokenizer.encode; the transformers fast tokenizer reads the same file
        from transformers import PreTrainedTokenizerFast
        tf = PreTrainedTokenizerFast(tokenizer_file=tokf); enc = lambda s: tf(s, add_special_tokens=False)["input_ids"]
    seqs, npre = [], []
    for t in texts:
        pr = enc(PREFIX.format(n=len(str(t).split())))
        tx = enc(str(t))[:max_text]
        seqs.append(pr + tx); npre.append(len(pr))
    ng = ngpu or max(1, torch.cuda.device_count())
    devs = [torch.device(f"cuda:{i}") for i in range(ng)] if torch.cuda.is_available() else [torch.device("cpu")] * ng
    log(f"glmflash: {len(texts)} rows, {sum(map(len, seqs))} tokens, prefix {npre[0]} tokens, {ng} GPU, orders {orders}")
    from safetensors import safe_open
    with safe_open(topf, framework="pt") as f:
        emb = f.get_tensor("embed_tokens.weight"); head = f.get_tensor("lm_head.weight").half(); fnorm = f.get_tensor("norm.weight")
    heads = [head.to(d) for d in devs]; del head
    lens = np.array([len(s) for s in seqs]); order_rows = np.argsort(-lens, kind="stable")
    # passes of rows (hidden streams of a pass live on the CPU), batches of rows inside a pass
    passes, cur, tsum = [], [], 0
    for i in order_rows:
        if cur and tsum + lens[i] > max_pass_tokens: passes.append(cur); cur, tsum = [], 0
        cur.append(int(i)); tsum += int(lens[i])
    passes.append(cur)
    res = {o: dict(lp=[None] * len(seqs), ent=[None] * len(seqs), rk=[None] * len(seqs), ev2=[None] * len(seqs)) for o in orders}
    tstart = time.time()
    for pi, rows in enumerate(passes):
        batches, cur = [], []
        for i in rows:
            if cur and (len(cur) + 1) * lens[cur[0]] > tok_budget: batches.append(cur); cur = []
            cur.append(i)
        batches.append(cur)
        H = {}
        for o in orders:
            for bi, b in enumerate(batches):
                Lb = int(lens[b[0]]); ids = torch.full((len(b), Lb), 0, dtype=torch.long)
                for r, i in enumerate(b): ids[r, :lens[i]] = torch.tensor(seqs[i])
                H[(o, bi)] = emb[ids].unsqueeze(2).expand(-1, -1, C["hc"], -1).contiguous()   # bf16 on the CPU
        log(f"pass {pi+1}/{len(passes)}: {len(rows)} rows, {len(batches)} batches, {sum(int(lens[i]) for i in rows)} tokens")
        qd = queue.Queue(); sem = threading.Semaphore(2)    # at most the current and the next layer in RAM
        stop = threading.Event()
        def loader():
            for li in range(C["L"]):
                sem.acquire()
                if stop.is_set(): return
                try: qd.put((li, _read_layer(lay[li])))
                except BaseException as e: qd.put((li, e)); return      # hand a read error to the main thread (no silent hang)
        th = threading.Thread(target=loader, daemon=True); th.start()
        seen = set()
        for li in range(C["L"]):
            tl = time.time(); _, P = qd.get(); tr = time.time() - tl
            if isinstance(P, BaseException): raise P
            prof = np.zeros((ng, 3))   # seconds in attention+upload / ffn / download per GPU
            def work(gi):
                dev = devs[gi]
                p = {k: (v.half() if v.dtype in (torch.float16, torch.bfloat16) else v).to(dev, non_blocking=True) for k, v in P.items()}
                with torch.no_grad():
                    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
                    groups, tg = [], 0
                    for key in sorted(k for k in H if k[1] % ng == gi):
                        nt = H[key].shape[0] * H[key].shape[1]
                        if not groups or not group_tok or tg + nt > group_tok or groups[-1][0][0] != key[0]: groups.append([]); tg = 0
                        groups[-1].append(key); tg += nt
                    for grp in groups:
                        t1 = time.time(); st = []
                        for key in grp:
                            h = H[key].to(dev, non_blocking=True).float(); hf, xn, ctx = attn_half(h, p, li, C)
                            st.append((key, h.shape, hf, xn, ctx)); del h
                        sync(); t2 = time.time()
                        y = ffn(torch.cat([q[3] for q in st]) if len(st) > 1 else st[0][3], p, li, C, grp[0][0])
                        sync(); t3 = time.time(); k0 = 0
                        for q in range(len(st)):
                            key, shp, hf, xn, ctx = st[q]; st[q] = None; k1 = k0 + xn.shape[0]
                            h = ffn_finish(hf, y[k0:k1], ctx, shp); k0 = k1
                            if not torch.isfinite(h).all(): log(f"  non-finite hidden at layer {li} batch {key}")
                            H[key] = h.to(torch.bfloat16).cpu()
                        prof[gi] += np.array([t2 - t1, t3 - t2, time.time() - t3])
                del p
                if dev.type == "cuda": torch.cuda.synchronize(dev); torch.cuda.empty_cache()
            kind = (C["types"][li], C["mlp"][li])
            if kind in seen: _run_threads(work, ng)
            else:            # first layer of a kind: one GPU after the other (torch loads linalg lazily and two threads race on it)
                for gi in range(ng): work(gi)
                seen.add(kind)
            del P; sem.release()
            if deadline and pi * C["L"] + li >= 4:
                done = pi * C["L"] + li + 1; eta = time.time() + (time.time() - tstart) / done * (len(passes) * C["L"] - done)
                if eta > deadline:
                    stop.set(); sem.release(); raise TimeoutError(f"projected end {eta - deadline:.0f}s after the deadline at layer {li}")
            if li < 6 or li % 5 == 0 or li == C["L"] - 1:
                log(f"  layer {li:2d} {C['types'][li][:6]} {C['mlp'][li]} wait-io {tr:.0f}s layer {time.time()-tl:.0f}s total {time.time()-t0:.0f}s attn/ffn/down {np.round(prof.max(0), 1).tolist()}")
        th.join()
        # head: mean of the streams, final norm, lm_head, per-token log-probabilities of the text tokens
        def head_work(gi):
            dev = devs[gi]; fn = fnorm.to(dev)
            with torch.no_grad():
                for key in sorted(H):
                    if key[1] % ng != gi: continue
                    o, bi = key; b = batches[bi]; h = H[key].to(dev).float().mean(2)
                    hn = rms(h, fn, C["eps"])
                    for r, i in enumerate(b):
                        a0, a1 = npre[i] - 1, int(lens[i]) - 1                 # positions predicting text tokens
                        if a1 <= a0: res[o]["lp"][i] = np.zeros(0, np.float32); res[o]["ent"][i] = res[o]["rk"][i] = res[o]["ev2"][i] = np.zeros(0, np.float32); continue
                        lg = torch.nn.functional.linear(hn[r, a0:a1].half(), heads[gi]).float()
                        ls = torch.log_softmax(lg, -1); tgt = torch.tensor(seqs[i][a0 + 1:a1 + 1], device=dev)
                        lpt = ls.gather(1, tgt[:, None])[:, 0]; pr = ls.exp()
                        res[o]["lp"][i] = lpt.cpu().numpy(); res[o]["ent"][i] = (-(pr * ls).sum(-1)).cpu().numpy()
                        res[o]["ev2"][i] = ((pr * ls * ls).sum(-1)).cpu().numpy()
                        res[o]["rk"][i] = (lg > lg.gather(1, tgt[:, None])).sum(-1).float().cpu().numpy()
        _run_threads(head_work, ng)
        del H
        log(f"pass {pi+1} done {time.time()-t0:.0f}s")
    out = {}
    for o in orders:
        R = res[o]
        Fm = np.array([summarise(R["lp"][i], R["ent"][i], R["rk"][i], R["ev2"][i]) for i in range(len(seqs))], np.float32)
        off = np.concatenate([[0], np.cumsum([len(R["lp"][i]) for i in range(len(seqs))])]).astype(np.int64)
        tokarr = np.stack([np.concatenate(R[k]) for k in ("lp", "ent", "ev2", "rk")], 1).astype(np.float32)
        out[o] = (Fm, tokarr, off)
    log(f"glmflash done {time.time()-t0:.0f}s")
    return out, npre


# ---------------------------------------------------------------- reader on the summaries (same code for the OOF tool and the submission)
def reader_X(Ff, Fg=None):
    """raw per-passage summaries (no prompt centring: the test has no prompt ids) of Flash, of GLM-5.3, their differences, log length"""
    cols = [j for j, c in enumerate(FEATS) if c != "n_tok"]
    parts = [Ff[:, cols]] + ([Fg[:, cols], Ff[:, cols] - Fg[:, cols]] if Fg is not None else []) + [np.log1p(Ff[:, :1])]
    return np.column_stack(parts).astype(np.float64)


def reader_fit_predict(Xfit, yfit, Xapp, K, C=0.1):
    """median fill + standardise on the fit rows, class-balanced multinomial LR; row-z-scored decision values"""
    from sklearn.linear_model import LogisticRegression
    med = np.nanmedian(Xfit, 0); med = np.where(np.isfinite(med), med, 0.0)
    f = lambda X: np.where(np.isfinite(X), X, med)
    A, B = f(Xfit), f(Xapp); mu, sd = A.mean(0), A.std(0) + 1e-9
    A, B = np.clip((A - mu) / sd, -8, 8), np.clip((B - mu) / sd, -8, 8)
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, yfit)
    D = np.zeros((len(B), K)); D[:, m.classes_] = m.decision_function(B)
    return (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)
