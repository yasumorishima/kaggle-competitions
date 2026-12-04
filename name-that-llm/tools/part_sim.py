# #26: pick one own part on top of the reader, paired prompt-grouped OOF test (same GroupKFold(5) by prompt as oof.py).
# Base = our OOF stack (kernels/tpu_oof, BA 0.455) and two strengthened versions (BA ~0.73):
#   gumbel : L + a*onehot(y) + Gumbel noise (as strong_sim.py; errors spread at random -> optimistic for any part)
#   temper : L + a*onehot(y), no noise (keeps the reader's own confusion structure: family errors stay correlated)
# Parts (each blended with weight w chosen by NESTED CV: w fit on the other 4 folds, applied to the held fold):
#   A bias : 18 class offsets for balanced accuracy (coordinate ascent)
#   B spec : within-family char-TF-IDF specialists (gemini-flash 3.6/3.7/3.8, gpt-5.5/5.6x3, claude-fable/glm/glm-flash),
#            fit on family rows of train + leak-guarded matched-clean extras; family mass kept, conditional reweighted
#   C rel  : prompt-relative stylometric head: dense style features, raw + minus the prompt-group mean (true groups and
#            groups recovered by capped TF-IDF clustering of each held fold), LR on train folds only
# Interval: 95% prompt bootstrap (2000 draws) of the paired BA difference; per-model recall change.
# usage: python3 -I part_sim.py <train.csv> <oof dir> <matched_clean.parquet> <out dir> [parts]
import sys, os, re, json, time, numpy as np, pandas as pd
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
TR, OD, EX, OUT = sys.argv[1:5]; PARTS = sys.argv[5] if len(sys.argv) > 5 else "ABC"
os.makedirs(OUT, exist_ok=True)
tr = pd.read_csv(TR); ids = pd.read_csv(f"{OD}/oof_ids.csv"); L0 = np.load(f"{OD}/oof_logp.npy").astype(float)
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); assert (ids.id.values == tr.id.values).all()
y = np.searchsorted(cls, tr.model.values); fold = ids.fold.values; pid_u, pid = np.unique(tr.prompt_id.values, return_inverse=True); NP = len(pid_u)
def ba(p, yy=y, w=None):
    w = np.ones(len(yy)) if w is None else w
    return np.mean(np.bincount(yy, weights=w * (p == yy), minlength=18) / np.maximum(np.bincount(yy, weights=w, minlength=18), 1e-9))
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, NP, NP), minlength=NP)[pid] for _ in range(2000)]).astype(float)
def paired(p0, p1):
    c0 = p0 == y; c1 = p1 == y; d = []
    for w in W:
        den = np.bincount(y, weights=w, minlength=18); d.append(np.mean((np.bincount(y, weights=w * c1, minlength=18) - np.bincount(y, weights=w * c0, minlength=18)) / den))
    return ba(p1) - ba(p0), np.percentile(d, 2.5), np.percentile(d, 97.5)
def recall(p): return np.bincount(y, weights=(p == y), minlength=18) / np.bincount(y, minlength=18)

# strengthened bases
def strong(kind, a, seed=1):
    r = np.random.default_rng(seed); L = L0 + a * np.eye(18)[y]
    return L + r.gumbel(size=L.shape) if kind == "gumbel" else L
bases = {"ours": L0}
for kind in ("gumbel", "temper"):
    lo, hi = 0.0, 20.0
    for _ in range(25):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if ba(strong(kind, m).argmax(1)) < 0.73 else (lo, m)
    bases[kind] = strong(kind, hi); log(kind, "a", round(hi, 3), "BA", round(ba(bases[kind].argmax(1)), 4))
for k, v in bases.items(): log("base", k, round(ba(v.argmax(1)), 4))

def nested(base, make, grid):
    """make(base, w) -> new log-scores; pick w per held fold on the other folds."""
    out = base.copy(); picks = []
    cand = {w: make(base, w) for w in grid}
    for k in range(5):
        o = fold != k; best = max(grid, key=lambda w: ba(cand[w][o].argmax(1), y[o])); picks.append(best)
        out[fold == k] = cand[best][fold == k]
    return out, picks

def report(name, base_name, base, new, picks):
    d, lo, hi = paired(base.argmax(1), new.argmax(1)); dr = recall(new.argmax(1)) - recall(base.argmax(1))
    log(f"{name} on {base_name}: BA {ba(base.argmax(1)):.4f} -> {ba(new.argmax(1)):.4f}  d {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  picks {picks}")
    log("   recall change:", " ".join(f"{c}:{v:+.2f}" for c, v in zip(cls, dr) if abs(v) >= 0.005))
    return dict(part=name, base=base_name, d=d, lo=lo, hi=hi, picks=[float(p) for p in picks], recall=dict(zip(cls.tolist(), dr.round(4).tolist())))
results = []

# ---------- A: class bias ----------
def fit_bias(L, yy, sweeps=3, grid=np.linspace(-1.5, 1.5, 31)):
    b = np.zeros(18)
    for _ in range(sweeps):
        for c in range(18):
            best = (ba((L + b).argmax(1), yy), b[c])
            for g in grid:
                bb = b.copy(); bb[c] = g; s = ba((L + bb).argmax(1), yy)
                if s > best[0] + 1e-12: best = (s, g)
            b[c] = best[1]
    return b
if "A" in PARTS:
    for bn, B in bases.items():
        Bs = B - logsumexp(B, 1, keepdims=True); out = B.copy(); bs = []
        for k in range(5):
            o = fold != k; b = fit_bias(Bs[o], y[o]); bs.append(np.abs(b).max()); out[fold == k] = Bs[fold == k] + b
        results.append(report("A_bias", bn, B, out, np.round(bs, 2)))

# ---------- dense style features ----------
MARK = ["—", "–", "-", ";", ":", ",", ".", "!", "?", "(", "\"", "'", "“", "’", "*", "…", "%", "/"]
FUNC = ["the", "and", "of", "to", "a", "in", "is", "that", "it", "this", "as", "for", "with", "but", "not", "or", "can", "be",
        "which", "while", "rather", "than", "often", "may", "might", "also", "such", "these", "its", "their", "more", "when"]
WR = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?"); SR = re.compile(r"[^.!?]+[.!?]+")
def dense(texts):
    rows = []
    for t in texts:
        tok = WR.findall(t); n = max(1, len(tok)); ch = max(1, len(t)); low = [w.lower() for w in tok]
        sl = np.array([len(WR.findall(s)) for s in SR.findall(t)] or [n], float); wl = np.array([len(w) for w in tok] or [0], float)
        rows.append(np.r_[np.log1p(n), np.log1p(ch), len(sl), sl.mean(), sl.std(), sl.max(), wl.mean(), wl.std(), len(set(low)) / n,
                          sum(c.isupper() for c in t) / ch, sum(c.isdigit() for c in t) / ch, sum(ord(c) > 127 for c in t) / ch,
                          np.mean([w[0].isupper() for w in tok]) if tok else 0, t.strip()[-1:] in ".!?",
                          [t.count(m) / n for m in MARK], [low.count(w) / n for w in FUNC]])
    return np.asarray(rows, float)

def capped_agglo(S, cap=18, thr=0.02):
    n = len(S); A = S.astype(np.float32).copy(); np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr: break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
        size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return lab

if "C" in PARTS:
    D = dense(tr.text.values); log("dense feats", D.shape)
    Grec = np.zeros(len(tr), int)
    for k in range(5):
        ii = np.nonzero(fold == k)[0]
        Xc = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(tr.text.values[ii])
        Grec[ii] = capped_agglo((Xc @ Xc.T).toarray()) + 100000 * k
    from sklearn.metrics import adjusted_rand_score as ARI
    log("recovered group ARI", round(ARI(pid, Grec), 4))
    def centre(D, g):
        u, inv = np.unique(g, return_inverse=True); M = np.zeros((len(u), D.shape[1])); np.add.at(M, inv, D)
        return D - (M / np.bincount(inv)[:, None])[inv]
    for gname, G in (("true", pid), ("recovered", Grec)):
        for fname, X in (("raw", D), ("raw+rel", np.hstack([D, centre(D, G)])), ("rel", centre(D, G))):
            H = np.zeros((len(tr), 18))
            for k in range(5):
                o = fold != k; sc = StandardScaler().fit(X[o])
                H[fold == k] = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(X[o]), y[o]).predict_log_proba(sc.transform(X[fold == k]))
            log(f"C head {fname} groups={gname}: alone BA {ba(H.argmax(1)):.4f}")
            if gname == "true" and fname == "raw": Hraw = H
            for bn, B in bases.items():
                new, picks = nested(B, lambda B_, w: B_ + w * H, [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
                results.append(report(f"C_{fname}_{gname}", bn, B, new, picks))
            if fname == "raw+rel":   # incremental over the absolute-feature head (public has an absolute style residual)
                for bn, B in bases.items():
                    Bp, _ = nested(B, lambda B_, w: B_ + w * Hraw, [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
                    new, picks = nested(B, lambda B_, w: B_ + w * H, [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
                    results.append(report(f"C_{fname}_{gname}_vs_rawhead", bn, Bp, new, picks))

# ---------- B: family specialists ----------
FAM = [["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"], ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
       ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]]
if "B" in PARTS:
    ex = pd.read_parquet(EX)[["text", "model"]]; ex = ex[ex.model.isin(cls)].drop_duplicates("text")
    ex = ex[~ex.text.str.strip().isin(set(tr.text.str.strip()))].reset_index(drop=True); ye = np.searchsorted(cls, ex.model.values)
    vg = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit(pd.concat([tr.text, ex.text]))
    Sim = (vg.transform(ex.text) @ vg.transform(tr.text).T).toarray(); keep = {k: Sim[:, fold == k].max(1) <= 0.15 for k in range(5)}; del Sim
    cache = f"{OUT}/spec_oof.npy"
    if os.path.exists(cache): SP = np.load(cache)
    else:
        SP = np.zeros((len(tr), 18))
        for fi, fam in enumerate(FAM):
            cc = np.searchsorted(cls, fam)
            for k in range(5):
                a = (fold != k) & np.isin(y, cc); ke = keep[k] & np.isin(ye, cc)
                txt = pd.concat([tr.text[a], ex.text[ke]]); yy = np.concatenate([y[a], ye[ke]])
                v1 = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=3, max_features=600000, dtype=np.float32, lowercase=False)
                X = v1.fit_transform(txt); Xb = v1.transform(tr.text[fold == k])
                m = LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(X, yy)
                SP[np.ix_(fold == k, m.classes_)] = m.predict_log_proba(Xb)
                ii = (fold == k) & np.isin(y, cc)
                log(f"spec {fi} fold {k}: rows {len(yy)}  in-family acc {np.mean(m.classes_[m.predict_log_proba(Xb)[ii[fold == k]].argmax(1)] == y[ii]):.3f}")
        np.save(cache, SP)
    def apply_spec(B, w):
        out = B - logsumexp(B, 1, keepdims=True)
        for fam in FAM:
            cc = np.searchsorted(cls, fam); z = out[:, cc]; tot = logsumexp(z, 1, keepdims=True)
            q = (z - tot) + w * SP[:, cc]; out[:, cc] = tot + q - logsumexp(q, 1, keepdims=True)
        return out
    for bn, B in bases.items():
        new, picks = nested(B, apply_spec, [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
        results.append(report("B_spec", bn, B, new, picks))
        # in-family conditional accuracy check, base vs spec only
    for fam in FAM:
        cc = np.searchsorted(cls, fam); ii = np.isin(y, cc)
        log(f"  family {fam}: base in-family acc {np.mean(cc[L0[ii][:, cc].argmax(1)] == y[ii]):.3f}  spec alone {np.mean(cc[SP[ii][:, cc].argmax(1)] == y[ii]):.3f}")
json.dump(results, open(f"{OUT}/part_sim_{PARTS}.json", "w"), indent=1)
log("done")
