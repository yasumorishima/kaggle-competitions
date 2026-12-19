"""Own fp2 fine-tune W (kernels/b5w): the fp2 peak transformer (own, kernels/fp2) is trained further with a
listwise loss inside the molecule's own mass window, i.e. on the exact decision the ranking channel makes.

fp2 v2 was trained per bit (BCE): every one of the 2048 Morgan bits counts the same, whether or not it separates the
isomers that actually compete in a +-10 ppm window. W adds a softmax over (truth + up to K decoys drawn from the same
window of the own candidate pool, train structures + own COCONUT), with the candidate score being exactly b5's
log-likelihood ll = sum_b [y_b log p_b + (1 - y_b) log(1 - p_b)]; the BCE term stays so p remains calibrated.
Written from scratch for this line; the idea of training the fingerprint model against same-window candidates is
credited to ahmedberatozer's v1 engine (read only).

The routine is deterministic for a given seed and step count and runs on CPU inside the submission kernel, so the
local paired check and the Kaggle run use the same code and the same number of steps.
"""
import time

import numpy as np

WS_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
              "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]


def build_set(comp, pm, pk, smi, exclude, fp2_tokens, fp2_bits, formula_mass, n_e=6000, n_c=6000, k_dec=15,
              ppm=10.0, seed=0, log=print, coco_keys=frozenset()):
    """Training examples: one spectrum (timsTOF first) of n_e Enveda-180 and n_c own-COCONUT structures (excluded
    keys never), with up to k_dec decoys from the pool window around the structure's formula mass."""
    import pyarrow.parquet as pq
    tp = comp + "/train.parquet"
    md = pq.read_table(tp, columns=["inchikey14", "adduct", "instrument_type", "ingest_lib",
                                    "molecular_formula"]).to_pandas()
    md["row"] = np.arange(len(md))
    md = md[md.adduct.isin(WS_ADDUCTS) & ~md.inchikey14.isin(exclude)]
    rs = np.random.RandomState(seed)
    e = sorted(md.inchikey14[md.ingest_lib == "enveda-180"].unique())
    e = set(rs.choice(e, min(n_e, len(e)), replace=False))
    c = sorted(set(md.inchikey14.unique()) & set(coco_keys) - e)
    c = set(rs.choice(c, min(n_c, len(c)), replace=False)) if c else set()
    md = md[md.inchikey14.isin(e | c)].copy()
    md["pri"] = (md.instrument_type == "timsTOF").astype(int)
    md = md.sample(frac=1.0, random_state=seed).sort_values("pri", ascending=False, kind="stable")
    md = md.drop_duplicates("inchikey14").sort_values("row")
    rows = md.row.values
    f = pq.ParquetFile(tp)
    want = set(rows.tolist())
    spec = {}
    start = 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        idx = [r - start for r in rows[(rows >= start) & (rows < start + n)]]
        if idx:
            t = f.read_row_group(g, columns=["precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]).take(idx)
            d = t.to_pandas()
            for r, x in zip(idx, d.itertuples(index=False)):
                spec[start + r] = x
        start += n
    assert want == set(spec)
    aidx = {a: i for i, a in enumerate(WS_ADDUCTS)}
    X = []
    for r, k, fo in zip(md.row.values, md.inchikey14.values, md.molecular_formula.values):
        s = spec[r]
        fm = formula_mass(fo)
        if not np.isfinite(fm) or not isinstance(smi.get(k), str):
            continue
        lo, hi = np.searchsorted(pm, [fm * (1 - ppm * 1e-6), fm * (1 + ppm * 1e-6)])
        dec = [x for x in pk[lo:hi] if x != k]
        if not dec:
            continue
        if len(dec) > k_dec:
            dec = list(rs.choice(dec, k_dec, replace=False))
        mz, it = fp2_tokens(s.ms2_mzs, s.ms2_normalized_intensities, float(s.precursor_mz))
        X.append((mz, it, float(s.precursor_mz), aidx.get(s.adduct, len(WS_ADDUCTS)), [k] + dec))
    keys = sorted(set(x for e_ in X for x in e_[4]))
    bits, ok = fp2_bits([smi.get(x) for x in keys])
    fpk = {x: np.packbits(b.astype(np.uint8)) for x, b, o in zip(keys, bits, ok) if o}
    X = [x for x in X if x[4][0] in fpk]
    log("W set", len(X), "examples", len(keys), "fingerprints", "decoys/example",
        float(np.mean([len(x[4]) - 1 for x in X])) if X else 0)
    return X, fpk


def finetune(net, X, fpk, steps=600, bs=64, lr=5e-5, tau=10.0, lam=1.0, seed=0, max_secs=4 * 3600, log=print):
    """steps of AdamW on BCE + lam * softmax-CE over the window candidates (score ll / tau). Returns net (eval)."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed + 1)
    K = max(len(x[4]) for x in X)
    n = len(X)
    MZ = np.stack([x[0] for x in X])
    IT = np.stack([x[1] for x in X])
    PR = np.array([x[2] for x in X], np.float32)
    AD = np.array([x[3] for x in X], np.int64)
    zero = np.zeros(next(iter(fpk.values())).shape, np.uint8)
    CB = np.zeros((n, K, zero.shape[0]), np.uint8)
    CM = np.zeros((n, K), bool)
    for i, x in enumerate(X):
        for j, c in enumerate(x[4]):
            if c in fpk:
                CB[i, j] = fpk[c]
                CM[i, j] = True
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    t0, done, tot = time.time(), 0, 0.0
    order = np.concatenate([rs.permutation(n) for _ in range(steps * bs // n + 1)])
    for s in range(steps):
        if time.time() - t0 > max_secs:
            log("W stopped by the time guard at step", s)
            break
        b = order[s * bs:(s + 1) * bs]
        logit = net(torch.from_numpy(MZ[b]), torch.from_numpy(IT[b]), torch.from_numpy(PR[b]), torch.from_numpy(AD[b]))
        y = torch.from_numpy(np.unpackbits(CB[b], axis=-1).astype(np.float32))   # B x K x 2048
        lp, l1p = nn.functional.logsigmoid(logit), nn.functional.logsigmoid(-logit)
        ll = (y * lp[:, None]).sum(-1) + ((1 - y) * l1p[:, None]).sum(-1)       # B x K
        ll = ll.masked_fill(~torch.from_numpy(CM[b]), -1e9)
        ce = nn.functional.cross_entropy(ll / tau, torch.zeros(len(b), dtype=torch.long))
        loss = bce(logit, y[:, 0]) + lam * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += float(ce)
        done = s + 1
        if done % 50 == 0:
            log(f"W step {done}/{steps} ce {tot / 50:.3f} {time.time() - t0:.0f}s")
            tot = 0.0
    net.eval()
    return net, {"steps": done, "examples": n, "secs": round(time.time() - t0, 1)}


W_CFG = dict(n_e=6000, n_c=6000, k_dec=15, steps=600, bs=64, lr=5e-5, tau=10.0, lam=1.0, seed=0)


def run_w(net, comp, coco_dir, fp2_tokens, fp2_bits, formula_mass, log=print, cfg=None, max_secs=4 * 3600):
    """The whole W step (same call in the kernel and in the local check): pool = train structures + own COCONUT,
    training structures exclude enveda-np-examples (the local check set). Returns (net, stats)."""
    import pickle

    import pandas as pd
    import pyarrow.parquet as pq
    c = dict(W_CFG, **(cfg or {}))
    t0 = time.time()
    meta = pq.read_table(comp + "/train.parquet", columns=["inchikey14", "normalized_smiles", "molecular_formula",
                                                           "ingest_lib"]).to_pandas()
    excl = set(meta.inchikey14[meta.ingest_lib == "enveda-np-examples"])
    S = meta.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles", "molecular_formula"]]
    S = pd.DataFrame({"k": S.inchikey14.values, "smiles": S.normalized_smiles.values,
                      "fM": [formula_mass(f) for f in S.molecular_formula.values]})
    del meta
    ck = frozenset()
    if coco_dir:
        cm = pickle.load(open(coco_dir + "/coco_meta.pkl", "rb"))
        co = pd.DataFrame({"k": cm["keys"], "smiles": cm["smiles"], "fM": np.load(coco_dir + "/coco_mass.npy")})
        ck = frozenset(co.k)
        S = pd.concat([S, co[~co.k.isin(set(S.k))]], ignore_index=True)
    S = S.dropna(subset=["fM"]).sort_values("fM").reset_index(drop=True)
    smi = dict(zip(S.k, S.smiles))
    X, fpk = build_set(comp, S.fM.values, S.k.values, smi, excl, fp2_tokens, fp2_bits, formula_mass,
                       n_e=c["n_e"], n_c=c["n_c"], k_dec=c["k_dec"], seed=c["seed"], log=log, coco_keys=ck)
    del S, smi
    log("W set built", round(time.time() - t0), "s")
    net, st = finetune(net, X, fpk, steps=c["steps"], bs=c["bs"], lr=c["lr"], tau=c["tau"], lam=c["lam"],
                       seed=c["seed"], max_secs=max_secs, log=log)
    st["build_secs"] = round(time.time() - t0 - st["secs"], 1)
    return net, st
