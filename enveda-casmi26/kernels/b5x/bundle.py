

# ==== b5x bundle (yasunorim; appended by kernels/b5x/build.py; own code only) ====
# Runs after b5's main() wrote submission.csv. Three own parts, each tested before only on public bases (e3 line):
#   F  fragment explanation (ours_frag = our eval/fragexp.py: explained share of sqrt intensity by 1-2 bond-cut
#      fragments, minus its chance rate on +-3/5/9 Da shifted spectra). b5 has no fragment channel at all (analog + fp2
#      only), so every molecule without a library match at the gate gets its top B5X_F_K re-ranked by
#      z(-log rank) + B5X_F_LAM * z(frag). (e3: +0.019 on E006 where no forward model scored, decoy +0.003.)
#   N  neutral-loss substructure evidence (ours_nl: naive Bayes on precursor - peak = hexose, SO3, CO2, ...; rates
#      measured by us on train), z(-log rank) + B5X_N_LAM * raw log likelihood, same molecules. (e3: +0.002.)
#   AE analog-edit structure (ours_ae + ours_aesite: a library analog one natural-product modification away, modified
#      cosine >= 0.95; its single edits not in the window pool are scored by our LightGBM site model fitted on simulated
#      enveda-180 molecules) at rank 2 when p >= B5X_AE_P, at rank 1 when p >= B5X_AE_R1 and the molecule's own
#      library match < B5X_AE_R1LIB. Products in the molecule's candidate window are skipped (b5 already ranks them).
# Each part is wrapped: on the scoring rerun a failure leaves the submission as it was; on the commit run it raises.
B5X_INFO = {}   # molecule_id -> (best library entropy match, set of window candidate inchikey14), filled by main()
B5X_DIR = "/kaggle/working/b5x_mods" if os.path.isdir("/kaggle/working") else os.path.abspath("b5x_mods")
B5X_RERUN = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
B5X_STATS = {}


def b5x_write_mods():
    import base64
    import zlib
    os.makedirs(B5X_DIR, exist_ok=True)
    for name, src in B5X_SRC.items():
        open(os.path.join(B5X_DIR, name), "w", encoding="utf-8").write(src)
    if B5X_DIR not in sys.path:
        sys.path.insert(0, B5X_DIR)
    return zlib.decompress(base64.b64decode(B5X_SITE_Z)).decode("utf-8") if B5X_SITE_Z else ""


def b5x_spectra(test):
    """molecule_id -> [(peaks Nx2, precursor, polarity)] for ours_frag, [(peaks, precursor)] for ours_nl, rows for ours_ae."""
    import ours_frag
    fr, nl, ae = {}, {}, {}
    for r in test.itertuples():
        m = str(r.molecule_id)
        pk = np.column_stack([np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64)])
        fr.setdefault(m, []).append((pk, float(r.precursor_mz), ours_frag.polarity_of(r.adduct, getattr(r, "ionization_mode", None))))
        nl.setdefault(m, []).append((pk, float(r.precursor_mz)))
        ae.setdefault(m, []).append((r.ionization_mode, r.adduct, float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities))
    return fr, nl, ae


def _b5x_frag_job(args):
    import ours_frag
    m, top, spectra, secs = args
    try:
        return m, ours_frag.score_list(top, spectra, secs)
    except Exception:   # noqa: BLE001
        return m, None


def b5x_frag(lists, frs, info):
    """F: re-rank the top B5X_F_K of molecules with no library match at the gate. lists: mid -> [smiles]."""
    import ours_frag
    ours_frag.DECOY_OFFSETS = (-9.0, -5.0, -3.0, 3.0, 5.0, 9.0) if B5X_F_DEC else ()
    t0 = time.time()
    jobs = [(m, l[:B5X_F_K], frs[m], B5X_F_SECS) for m, l in lists.items()
            if len(l) >= 2 and frs.get(m) and info.get(m, (0.0,))[0] < LIB_GATE]
    out, n1, nskip = dict(lists), 0, 0
    dl = t0 + 60 * B5X_F_MIN
    # sequential on purpose: a fork pool after torch's threads can deadlock (seen locally); 650 molecules took 46 s on
    # 4 processes, so one process stays within a few minutes
    for job in jobs:
        m, sc = _b5x_frag_job(job) if time.time() <= dl else (job[0], None)
        if sc is None:
            nskip += 1
            continue
        top = lists[m][:B5X_F_K]
        new = [top[i] for i in ours_frag.rerank(top, sc, B5X_F_LAM)] + lists[m][len(top):]
        n1 += new[0] != lists[m][0]
        out[m] = new
    B5X_STATS["F"] = dict(eligible=len(jobs), top1_changed=n1, skipped=nskip, seconds=round(time.time() - t0, 1))
    log("B5X F", B5X_STATS["F"])
    return out


def b5x_nl(lists, nls, info):
    """N: neutral-loss re-rank of the same molecules (no library match at the gate) with a diagnostic loss."""
    import ours_nl
    ours_nl.USE_IONS = False
    t0 = time.time()
    out, nseen, n1 = dict(lists), 0, 0
    for m, l in lists.items():
        if len(l) < 2 or not nls.get(m) or info.get(m, (0.0,))[0] >= LIB_GATE:
            continue
        seen = ours_nl.observed(nls[m])
        if not any(seen.values()):
            continue
        nseen += 1
        top = l[:B5X_N_K]
        new = [top[i] for i in ours_nl.rerank(top, ours_nl.score_list(top, seen), B5X_N_LAM)] + l[len(top):]
        n1 += new[0] != l[0]
        out[m] = new
    B5X_STATS["N"] = dict(with_loss=nseen, top1_changed=n1, seconds=round(time.time() - t0, 1))
    log("B5X N", B5X_STATS["N"])
    return out


def b5x_ae_library(train_path, strip=()):
    import ours_ae
    import ours_aelib
    d = os.path.join(B5X_DIR, "aelib")
    if not os.path.isfile(os.path.join(d, "ae_lib.npz")):
        ours_aelib.main(train_path, d)
    st = pd.read_parquet(os.path.join(d, "ae_struct.parquet"))
    lib = ours_ae.Library(os.path.join(d, "ae_lib.npz"), st.smiles.tolist(),
                          pd.read_parquet(os.path.join(d, "ae_groups.parquet")).group.tolist())
    if strip:   # validation: held-out structures leave the analog library
        lib.mask = st.inchikey14.isin(set(strip)).values
    return lib


def b5x_key14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:   # noqa: BLE001
        return None


def b5x_ae(lists, aes, frs, info, lib, model):
    """AE: one analog-edit product per molecule at rank 2 (p >= B5X_AE_P) or rank 1 (p >= B5X_AE_R1, own library < R1LIB).
    Returns (lists, {mid: (rank, smiles, p)})."""
    import ours_ae
    import ours_aesite
    import ours_frag
    ours_frag.DECOY_OFFSETS = ()   # the site model was fitted on the plain fragment explanation
    t0 = time.time()
    out, ins = dict(lists), {}
    st = dict(with_spectra=0, gated=0, below_p=0, rank2=0, rank1=0, r1_lib_blocked=0, errors=0)
    for m, l in lists.items():
        if not l or not aes.get(m) or time.time() - T0 > B5X_DEADLINE_H * 3600:
            continue
        try:
            q = ours_ae.query_specs(aes[m])
            if not q:
                continue
            st["with_spectra"] += 1
            ex = set(info.get(m, (0.0, set()))[1]) | {x for x in map(b5x_key14, l) if x}
            X, inf = ours_aesite.product_rows(lib, q, frs[m], ours_frag, exclude=ex, tau=B5X_AE_TAU)
            st["gated"] += int(bool(inf.get("gate")))
            if X is None:
                continue
            pp = model.predict(X)
            j = int(np.argmax(pp))
            if pp[j] < B5X_AE_P:
                st["below_p"] += 1
                continue
            s = inf["smiles"][j]
            if B5X_AE_R1 and pp[j] >= B5X_AE_R1:
                lm = 0.0   # own library match: best plain modified cosine at the same precursor and group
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
                if lm < B5X_AE_R1LIB:
                    out[m] = ([s] + [x for x in l if x != s])[:25]
                    ins[m] = (1, s, float(pp[j]))
                    st["rank1"] += 1
                    continue
                st["r1_lib_blocked"] += 1
            out[m] = ([l[0], s] + [x for x in l[1:] if x != s])[:25]
            ins[m] = (2, s, float(pp[j]))
            st["rank2"] += 1
        except Exception:   # noqa: BLE001
            st["errors"] += 1
    st["seconds"] = round(time.time() - t0, 1)
    B5X_STATS["AE"] = st
    log("B5X AE", st)
    return out, ins


def b5x_bundle():
    """Post-process submission.csv with the parts switched on in B5X_PARTS."""
    sp = "submission.csv"
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lists = {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    test = pd.read_parquet(COMP + "/test.parquet")
    model_txt = b5x_write_mods()
    frs, nls, aes = b5x_spectra(test)
    info = B5X_INFO
    log("B5X parts", B5X_PARTS, "molecules", len(lists), "no library match at the gate",
        sum(info.get(m, (0.0,))[0] < LIB_GATE for m in lists))
    for part in B5X_PARTS:
        if time.time() - T0 > B5X_DEADLINE_H * 3600:
            log("B5X", part, "skipped: past", B5X_DEADLINE_H, "h")
            continue
        try:
            if part == "F":
                lists = b5x_frag(lists, frs, info)
            elif part == "N":
                lists = b5x_nl(lists, nls, info)
            elif part == "AE":
                lib = b5x_ae_library(COMP + "/train.parquet")
                model = lgb.Booster(model_str=model_txt)
                lists, _ = b5x_ae(lists, aes, frs, info, lib, model)
        except Exception as e:   # noqa: BLE001
            if not B5X_RERUN:
                raise
            log("B5X", part, "FAILED -> kept as is", repr(e))
    new = sub.assign(smiles=[";".join(lists[str(m)][:25]) for m in sub.molecule_id])
    assert new.smiles.str.split(";").map(lambda a: 1 <= len(a) <= 25 and all(a) and len(set(a)) == len(a)).all()
    new.to_csv(sp + ".tmp", index=False)
    os.replace(sp + ".tmp", sp)
    log("B5X done", json.dumps(B5X_STATS))
