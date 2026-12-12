

# ==== b5x2 (yasunorim; appended by kernels/b5x2/build.py after the b5x bundle; own code only) ====
# AE widened: b5x puts ONE analog-edit product per molecule at rank 2 (or 1). Here every product of the molecule is
# scored by the same site model, and up to B5X2_K products with p >= B5X2_P go to consecutive ranks 2, 3, ... (the
# best one to rank 1 under b5x's rule: p >= B5X_AE_R1 and own library match < B5X_AE_R1LIB, the old rank 1 then stays
# at 2 and the others follow at 3, ...). The analog gate is B5X2_TAU (b5x: 0.95). With K = 1, P = 0.10, TAU = 0.95 this
# is exactly b5x's AE. Settings chosen on an exploration half of the local validation and checked on the other half
# (kernels/b5x2/val_rules.py).


def b5x2_table(lists, aes, frs, info, lib, model, tau, top=5):
    """{mid: (products [(key, smiles, p)] best first, own library match)} for molecules whose analog gate opens."""
    import ours_ae
    import ours_aesite
    import ours_frag
    ours_frag.DECOY_OFFSETS = ()   # the site model was fitted on the plain fragment explanation
    t0, tab, err = time.time(), {}, 0
    for m, l in lists.items():
        if not l or not aes.get(m) or time.time() - T0 > B5X_DEADLINE_H * 3600:
            continue
        try:
            q = ours_ae.query_specs(aes[m])
            if not q:
                continue
            ex = set(info.get(m, (0.0, set()))[1]) | {x for x in map(b5x_key14, l) if x}
            X, inf = ours_aesite.product_rows(lib, q, frs[m], ours_frag, exclude=ex, tau=tau, top=top)
            if X is None:
                continue
            pp = model.predict(X)
            o = np.argsort(-pp, kind="stable")
            lm = 0.0   # own library match: best plain modified cosine at the same precursor and group (b5x's rule)
            for gq, pq_, qm, qi in q:
                gi = lib.gid.get(gq)
                if gi is None:
                    continue
                rr, pr = lib.by_g[gi]
                for t in range(np.searchsorted(pr, pq_ - 0.005), np.searchsorted(pr, pq_ + 0.005)):
                    r = rr[t]
                    if lib.mask is not None and lib.mask[int(lib.sidx[r])]:
                        continue
                    n_ = int(lib.n[r])
                    lm = max(lm, ours_ae.modcos(qm, qi, lib.mz[r, :n_].astype(np.float64), lib.it[r, :n_].astype(np.float64), 0.0, 0.01))
            tab[m] = ([(inf["keys"][j], inf["smiles"][j], float(pp[j])) for j in o], float(lm))
        except Exception:   # noqa: BLE001
            err += 1
    log("B5X2 table tau", tau, "molecules", len(tab), "errors", err, "seconds", round(time.time() - t0, 1))
    return tab


def b5x2_apply(l, prods, lm, P, K, R1, R1LIB):
    """Insert up to K products with p >= P (best first) into list l; returns (new list, n inserted, rank-1 used)."""
    sel, seen = [], set(l)
    for k_, s_, p_ in prods:
        if p_ < P or len(sel) >= K:
            break
        if s_ not in seen:
            sel.append((s_, p_))
            seen.add(s_)
    if not sel or not l:
        return l, 0, False
    if R1 and sel[0][1] >= R1 and lm < R1LIB:
        out = [sel[0][0], l[0]] + [s for s, _ in sel[1:]] + l[1:]
        return out[:25], len(sel), True
    out = [l[0]] + [s for s, _ in sel] + l[1:]
    return out[:25], len(sel), False


def b5x_ae(lists, aes, frs, info, lib, model):   # noqa: F811 -- replaces b5x's single-product AE
    t0 = time.time()
    tab = b5x2_table(lists, aes, frs, info, lib, model, B5X2_TAU)
    out, ins = dict(lists), {}
    st = dict(gated=len(tab), molecules=0, products=0, rank1=0)
    for m, (prods, lm) in tab.items():
        new, n, r1 = b5x2_apply(lists[m], prods, lm, B5X2_P, B5X2_K, B5X_AE_R1, B5X_AE_R1LIB)
        if n:
            out[m] = new
            ins[m] = (n, r1)
            st["molecules"] += 1
            st["products"] += n
            st["rank1"] += int(r1)
    st.update(tau=B5X2_TAU, p=B5X2_P, k=B5X2_K, seconds=round(time.time() - t0, 1))
    B5X_STATS["AE"] = st
    log("B5X2 AE", st)
    return out, ins
