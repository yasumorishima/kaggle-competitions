# ntl4 "distinct pair" rule, measured as built (kernels/ntl4/ours_distinct.py) on our prompt-grouped OOF (kernels/tpu_oof,
# BA 0.455; the reader never saw these prompts), in a hidden-test-like draw of ~4,000 passages: every prompt keeps 1 or 2
# passages (pair share f). Train prompts give the scored rows; open-pool v21/v22 additions (12-08, new prompts, never in
# any reader) fill the draw up to ~4,000 rows as distractors, so the pair finder meets as many near-topic strangers as on
# the hidden test. Sharpening k pushes the OOF toward the 0.73 stack (independent errors: optimistic). Paired vs. no rule.
# usage: python3 -I distinct_sim2.py <train.csv> <oof dir> <open pool v22 parquet> <ntl4 dir> [reps]
import sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, sys.argv[4]); import ours_distinct as OD
tr = pd.read_csv(sys.argv[1]); D = sys.argv[2]; REPS = int(sys.argv[5]) if len(sys.argv) > 5 else 20
meta = json.load(open(f"{D}/oof_meta.json")); ids = pd.read_csv(f"{D}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = list(meta["classes"]); y = np.searchsorted(cls, tr.model.values); K = 18
L0 = np.load(f"{D}/oof_logp.npy").astype(np.float64); L0 -= np.logaddexp.reduce(L0, 1, keepdims=True)
pool = pq.read_table(sys.argv[3], columns=["text", "prompt_group", "model"]).to_pandas().iloc[238750:]
pool = pool[pool.text.str.split().str.len().between(40, 250)]
pg = pool.groupby("prompt_group").indices; pkeys = list(pg)
pid = pd.factorize(tr.prompt_id)[0]; NP = pid.max() + 1; rows_of = [np.nonzero(pid == p)[0] for p in range(NP)]
ba = lambda p, yy: np.mean([np.mean(p[yy == k] == k) for k in range(K) if (yy == k).any()])
for k in (0.0, 2.0):
    for f in (0.3, 0.6):
        rng = np.random.default_rng(7 + int(k) + int(10 * f)); d_ = {}; st = []
        for _ in range(REPS):
            tri = []
            for p in range(NP):
                tri.extend(rng.choice(rows_of[p], 2 if rng.random() < f else 1, replace=False))
            tri = np.array(tri); texts = list(tr.text.values[tri]); grp = list(pid[tri])
            for g in rng.choice(len(pkeys), 4000, replace=False):
                if len(texts) >= 4000: break
                r = pg[pkeys[g]]; r = rng.choice(r, min(len(r), 2 if rng.random() < f else 1), replace=False)
                texts += list(pool.text.values[r]); grp += [10 ** 6 + g] * len(r)
            n_tr = len(tri); grp = np.array(grp)
            L = L0 if k == 0 else (lambda Z: Z - np.logaddexp.reduce(Z, 1, keepdims=True))(L0 + k * np.eye(K)[y] + rng.gumbel(size=L0.shape))
            # distractors get a flat-ish random posterior (their labels are not scored)
            Lall = np.vstack([L[tri], np.log(rng.dirichlet(np.full(K, .3), len(texts) - n_tr) + 1e-9)])
            P = np.exp(Lall); P /= P.sum(1, keepdims=True); base = P.argmax(1)
            pairs = OD.find_pairs(texts, [str(i) for i in range(len(texts))])
            prec = np.mean([grp[u] == grp[v] for u, v, s in pairs]) if pairs else np.nan
            for M in (np.log(2), np.log(4)):
                new, info = OD.distinct_pairs(P, base, pairs, cls, max_loss=M)
                d_.setdefault(round(M, 2), []).append((ba(new[:n_tr], y[tri]) - ba(base[:n_tr], y[tri]), info["moved"], prec, len(pairs), n_tr))
        for M, v in d_.items():
            v = np.array(v, float)
            print(f"k={k} f={f} max_loss={M}: dBA {v[:,0].mean():+.4f} [{np.quantile(v[:,0],.025):+.4f}, {np.quantile(v[:,0],.975):+.4f}]"
                  f" moved/4000 {v[:,1].mean():.1f}, pairs {v[:,3].mean():.0f}, same-prompt precision {np.nanmean(v[:,2]):.3f}, scored rows {v[:,4].mean():.0f}")
