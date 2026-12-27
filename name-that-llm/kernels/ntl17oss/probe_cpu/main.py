# ==== ours (yasunorim): ntl17 — gpt-oss-20b likelihood with our own layer code (kaggle-notes #26, 12-27) ======================
# Why: the only parts that moved our stack came from outside it, and the biggest was GLM's own likelihood (ntl12, d' 1.2-2.4).
# The remaining loss is inside gpt-5.x; gpt-oss-20b is OpenAI's open model, the nearest relative we can run. Like ntl12, the
# forward pass is our own: the MXFP4 expert weights stay packed on the GPUs (about 9.5 GB) and each expert is unpacked to fp32
# only while it is used, so the 21B MoE fits on two T4s without a 42 GB bf16 copy. Architecture from config.json: RMSNorm,
# GQA attention with biases and learned sinks, alternating 128-token sliding / full attention, YaRN RoPE, top-k MoE with the
# clamped SwiGLU (alpha, limit) and biases. Output per text: the same 13 log-prob / entropy statistics as ntl16 (FEATS).
import glob, json, math, os, time
import numpy as np
FEATS = ["lp_mean", "lp_std", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "ent_mean", "ent_std", "lp_plus_ent", "top1", "top10", "log_ntok"]
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

def unpack_mxfp4(blocks, scales):
    """[..., G, 16] uint8 + [..., G] uint8 exponent (bias 127) -> [..., G*32] float32 (low nibble first)."""
    import torch
    lut = torch.tensor(FP4, dtype=torch.float32, device=blocks.device); pre = blocks.shape[:-2]; G, B = blocks.shape[-2:]
    b = blocks.reshape(-1, B); s = scales.reshape(-1, 1).to(torch.int32) - 127
    out = torch.empty(b.shape[0], B * 2, dtype=torch.float32, device=blocks.device)
    out[:, 0::2] = lut[(b & 0x0F).long()]; out[:, 1::2] = lut[(b >> 4).long()]
    out = torch.ldexp(out, s); return out.reshape(*pre, G * B * 2)

def yarn_inv_freq(cfg):
    rs = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]; base = float(cfg.get("rope_theta") or rs["rope_theta"])
    pos = base ** (np.arange(0, hd, 2) / hd); inv = 1.0 / pos
    if rs.get("rope_type", rs.get("type")) != "yarn": return inv, 1.0
    f = float(rs["factor"]); bf, bs = float(rs.get("beta_fast", 32)), float(rs.get("beta_slow", 1)); om = float(rs["original_max_position_embeddings"])
    att = rs.get("attention_factor") or (0.1 * math.log(f) + 1.0)
    cd = lambda nr: (hd * math.log(om / (nr * 2 * math.pi))) / (2 * math.log(base))
    lo, hi = cd(bf), cd(bs)
    if rs.get("truncate", True): lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, hd - 1)
    if lo == hi: hi += 0.001
    ramp = np.clip((np.arange(hd // 2) - lo) / (hi - lo), 0, 1); ext = 1 - ramp
    return (1.0 / (f * pos)) * (1 - ext) + inv * ext, float(att)

class GptOss:
    def __init__(self, d, devices, log=print):
        import torch
        from safetensors import safe_open
        self.t, self.log = torch, log; c = json.load(open(f"{d}/config.json")); self.c = c
        self.nl, self.H, self.KV = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or c["hidden_size"] // self.H; self.eps = c["rms_norm_eps"]; self.k = c.get("num_experts_per_tok", c.get("experts_per_token", 4))
        self.win = c.get("sliding_window") or 0; self.types = c.get("layer_types") or ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(self.nl)]
        self.alpha, self.limit = float(c.get("swiglu_alpha", 1.702)), float(c.get("swiglu_limit", 7.0))
        where = {}
        for f in sorted(glob.glob(f"{d}/*.safetensors")):
            with safe_open(f, "pt") as h:
                for k in h.keys(): where[k] = f
        hs = {f: safe_open(f, "pt") for f in set(where.values())}
        self.dev = [torch.device(x) for x in devices]; per = math.ceil(self.nl / len(self.dev)); self.ld = [self.dev[min(i // per, len(self.dev) - 1)] for i in range(self.nl)]
        def g(k, dev, f32=True):
            x = hs[where[k]].get_tensor(k); return (x.float() if f32 and x.is_floating_point() else x).to(dev)
        self.emb = g("model.embed_tokens.weight", self.dev[0]); self.norm = g("model.norm.weight", self.dev[-1]); self.head = g("lm_head.weight", self.dev[-1])
        self.L = []
        for i in range(self.nl):
            p, dv = f"model.layers.{i}.", self.ld[i]; a = p + "self_attn."; m = p + "mlp."
            self.L.append({n: g(k, dv, f32=not k.endswith(("_blocks", "_scales"))) for n, k in [
                ("ln1", p + "input_layernorm.weight"), ("ln2", p + "post_attention_layernorm.weight"),
                ("qw", a + "q_proj.weight"), ("qb", a + "q_proj.bias"), ("kw", a + "k_proj.weight"), ("kb", a + "k_proj.bias"),
                ("vw", a + "v_proj.weight"), ("vb", a + "v_proj.bias"), ("ow", a + "o_proj.weight"), ("ob", a + "o_proj.bias"), ("sink", a + "sinks"),
                ("rw", m + "router.weight"), ("rb", m + "router.bias"),
                ("gub", m + "experts.gate_up_proj_blocks"), ("gus", m + "experts.gate_up_proj_scales"), ("gubias", m + "experts.gate_up_proj_bias"),
                ("dnb", m + "experts.down_proj_blocks"), ("dns", m + "experts.down_proj_scales"), ("dnbias", m + "experts.down_proj_bias")]})
        self.down_T = False   # the square down projection: orientation checked on real text by orient()
        inv, self.att = yarn_inv_freq(c); self.inv = torch.tensor(inv, dtype=torch.float32)
        log("gpt-oss loaded", self.nl, "layers on", devices, {str(x): round(torch.cuda.memory_allocated(x) / 2**30, 1) for x in self.dev if x.type == "cuda"})

    def rms(self, x, w): return w * (x * self.t.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))
    def rope(self, x, cs, sn):
        a, b = x.chunk(2, -1); return self.t.cat([a * cs - b * sn, b * cs + a * sn], -1)

    def layer(self, i, x, am, cs, sn):
        torch, P = self.t, self.L[i]; B, T, D = x.shape
        h = self.rms(x, P["ln1"])
        q = (h @ P["qw"].T + P["qb"]).view(B, T, self.H, self.hd).transpose(1, 2)
        k = (h @ P["kw"].T + P["kb"]).view(B, T, self.KV, self.hd).transpose(1, 2)
        v = (h @ P["vw"].T + P["vb"]).view(B, T, self.KV, self.hd).transpose(1, 2)
        q, k = self.rope(q, cs, sn), self.rope(k, cs, sn); r = self.H // self.KV
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        ii = torch.arange(T, device=x.device); ok = ii[None, :] <= ii[:, None]
        if self.types[i] == "sliding_attention" and self.win: ok = ok & (ii[None, :] > ii[:, None] - self.win)
        ok = ok[None, None] & (am[:, None, None, :] > 0); ok = ok | torch.eye(T, dtype=torch.bool, device=x.device)[None, None]
        s = s.masked_fill(~ok, -1e30); sk = P["sink"].view(1, self.H, 1, 1).expand(B, self.H, T, 1)
        cmb = torch.cat([s, sk], -1); cmb = cmb - cmb.max(-1, keepdim=True).values; pr = torch.softmax(cmb, -1)[..., :-1]
        o = (pr @ v).transpose(1, 2).reshape(B, T, self.H * self.hd); x = x + o @ P["ow"].T + P["ob"]
        h = self.rms(x, P["ln2"]).reshape(B * T, D); rl = h @ P["rw"].T + P["rb"]
        tv, ti = rl.topk(self.k, -1); tw = torch.softmax(tv, -1); out = torch.zeros_like(h)
        for e in ti.unique().tolist():
            sel = (ti == e); rows = sel.any(-1).nonzero()[:, 0]; w = (tw * sel).sum(-1)[rows]
            Wgu = unpack_mxfp4(P["gub"][e], P["gus"][e]); gu = h[rows] @ Wgu.T + P["gubias"][e]; del Wgu
            gt, up = gu[:, 0::2].clamp(max=self.limit), gu[:, 1::2].clamp(-self.limit, self.limit)
            gl = gt * torch.sigmoid(gt * self.alpha); Wd = unpack_mxfp4(P["dnb"][e], P["dns"][e])
            if self.down_T: Wd = Wd.T
            out.index_add_(0, rows, ((up + 1) * gl @ Wd.T + P["dnbias"][e]) * w[:, None]); del Wd
        return x + out.view(B, T, D)

    def logits(self, ids, am):
        torch = self.t; T = ids.shape[1]; x = self.emb[ids.to(self.dev[0])]
        a = torch.arange(T, dtype=torch.float32)[:, None] * self.inv[None]; cs0, sn0 = torch.cos(a) * self.att, torch.sin(a) * self.att
        for i in range(self.nl):
            dv = self.ld[i]; x = x.to(dv); x = self.layer(i, x, am.to(dv), cs0.to(dv), sn0.to(dv))
        return self.rms(x.to(self.dev[-1]), self.norm)          # final hidden; the 201k-vocab logits are made one row at a time

def _mean_lp(M, ids, am):
    lg = M.logits(ids, am) @ M.head.T; lsm = M.t.log_softmax(lg[:, :-1], -1); tg = ids[:, 1:].to(lsm.device)
    lp = lsm.gather(-1, tg[..., None])[..., 0]; mk = am[:, 1:].to(lsm.device).float(); return float((lp * mk).sum() / mk.sum())

def orient(M, X, log=print):
    """both orientations of the square down projection on 6 real texts; keep the one the model finds more likely."""
    torch = M.t; xs = X[:6]; L = max(len(x) for x in xs); ids = torch.zeros((len(xs), L), dtype=torch.long); am = torch.zeros_like(ids)
    for r, x in enumerate(xs): ids[r, :len(x)] = torch.tensor(x); am[r, :len(x)] = 1
    with torch.no_grad():
        M.down_T = False; a = _mean_lp(M, ids, am); M.down_T = True; b = _mean_lp(M, ids, am)
    M.down_T = b > a; log("gpt-oss orientation check: mean lp as stored", round(a, 3), "transposed", round(b, 3), "-> transposed" if M.down_T else "-> as stored")
    return max(a, b)

def gptoss_features(texts, model_dir, devices=None, maxlen=320, tok_budget=None, log=print, deadline=None):
    import torch
    if not torch.cuda.is_available(): torch.set_num_threads(os.cpu_count() or 4)
    tok_budget = tok_budget or (2048 if torch.cuda.is_available() else 8192)   # CPU: fewer, larger batches (each batch unpacks every expert)
    from transformers import AutoTokenizer
    t0 = time.time(); devices = devices or ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])
    tok = AutoTokenizer.from_pretrained(model_dir); M = GptOss(model_dir, devices, log=log)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|startoftext|>")
    X = [[bos] + tok(t, add_special_tokens=False)["input_ids"][:maxlen] for t in texts]
    best = orient(M, X, log=log); assert best > -6.0, f"gpt-oss forward looks wrong (mean lp {best:.2f})"
    out = np.full((len(X), len(FEATS)), np.nan, np.float32); srt = np.argsort([len(x) for x in X]); s = 0; nb = 0
    with torch.no_grad():
        while s < len(X):
            L = len(X[srt[min(len(X) - 1, s)]]); n = max(1, tok_budget // max(L, 1)); idx = srt[s:s + n]; L = max(len(X[i]) for i in idx)
            ids = torch.zeros((len(idx), L), dtype=torch.long); am = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx): ids[r, :len(X[i])] = torch.tensor(X[i]); am[r, :len(X[i])] = 1
            lg = M.logits(ids, am)
            for r, i in enumerate(idx):
                k_ = len(X[i]) - 1; lsm = torch.log_softmax(lg[r, :k_] @ M.head.T, -1); tg = ids[r, 1:k_ + 1].to(lsm.device)
                lp = lsm.gather(-1, tg[:, None])[:, 0]; en = -(lsm.exp() * lsm).sum(-1); rk = (lsm > lp[:, None]).sum(-1)
                a, e, kk = lp.cpu().numpy(), en.cpu().numpy(), rk.cpu().numpy()
                out[i] = [a.mean(), a.std(), *np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9]), e.mean(), e.std(), (a + e).mean(), (kk == 0).mean(), (kk < 10).mean(), np.log(k_)]
            del lg; s += len(idx); nb += 1
            if nb % 10 == 1: log("gpt-oss", s, len(X), round(time.time() - t0), "s", "mean lp so far", round(float(np.nanmean(out[:, 0])), 3), "top1", round(float(np.nanmean(out[:, 10])), 3))
            if deadline and time.time() > deadline: log("gpt-oss deadline at", s); break
    log("gpt-oss done", round(time.time() - t0), "s"); return out

import pandas as pd
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
tr = pd.read_csv(sorted(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True))[0])
d = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "gpt-oss" in p.lower() and "/original" not in p.lower()}, key=len)[0]
log("model", d, sorted(os.listdir(d))[:20])
GPT = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]; os.makedirs("/kaggle/working/lik", exist_ok=True)
p1 = np.concatenate([tr.index[tr.model == m].values[:75] for m in GPT]); F = np.full((len(tr), len(FEATS)), np.nan, np.float32)
t1 = time.time(); F[p1] = gptoss_features(list(tr.text.values[p1]), d, log=log); sec_row = (time.time() - t1) / len(p1)
def dp(x, a, b):
    xa, xb = x[(tr.model == a).values & np.isfinite(x)], x[(tr.model == b).values & np.isfinite(x)]
    return float((xa.mean() - xb.mean()) / np.sqrt(0.5 * (xa.var() + xb.var()) + 1e-12))
pairs = [(a, b) for i, a in enumerate(GPT) for b in GPT[i + 1:]]
D = {f"{a}|{b}": {f: round(dp(F[:, j], a, b), 3) for j, f in enumerate(FEATS)} for a, b in pairs}
top = max(abs(v) for x in D.values() for v in x.values())
rep = dict(ids=tr.id.tolist(), feats=FEATS, models={"gptoss": d}, phase1_rows=len(p1), sec_per_row_incl_load=round(sec_row, 3), dprime_gpt=D, max_abs_dprime=round(top, 3),
           mean_lp_by_class=tr.assign(v=F[:, 0]).groupby("model").v.mean().round(3).dropna().to_dict())
log(json.dumps(rep["dprime_gpt"])); log("max |d'|", top, "sec/row", sec_row)
np.save("/kaggle/working/lik/gptoss.npy", F); json.dump(rep, open("/kaggle/working/lik/report.json", "w"))
if top >= 0.8:
    rest = np.setdiff1d(np.arange(len(tr)), p1); t2 = time.time()
    F[rest] = gptoss_features(list(tr.text.values[rest]), d, log=log, deadline=T0 + 8.3 * 3600)
    rep.update(phase2_rows=int(np.isfinite(F[:, 0]).sum()) - len(p1), sec_per_row_phase2=round((time.time() - t2) / len(rest), 3),
               mean_lp_by_class=tr.assign(v=F[:, 0]).groupby("model").v.mean().round(3).to_dict())
    np.save("/kaggle/working/lik/gptoss.npy", F); json.dump(rep, open("/kaggle/working/lik/report.json", "w"))
log("done", {k: rep[k] for k in rep if k not in ("ids", "dprime_gpt")})
