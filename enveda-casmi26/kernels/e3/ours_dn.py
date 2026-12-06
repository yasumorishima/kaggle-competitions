# ===== Ours (12-07): de novo candidate insertion, weak group only =====
# Built on aideesis "casmi26 522 dn insert" v2 (its last cell) and the dataset aideesis/casmi26-dn-model-v1
# (model_defs.py, merge_lib.py, bpe.json, dnv1_best.pt: a spectrum-to-SMILES transformer). The model proposes structures
# per spectrum; merge_lib.merge_lists puts the best formula-consistent new one at rank 3 (+ up to 4 at the tail), or moves
# a proposal already in the list below rank 3 up to rank 3.
# Our changes against the public cell: (1) only the weak group (STRAT's group: no library match >= 0.825, rank 1 left
# alone by the external library, positive mode only) is touched, and only its spectra are decoded; (2) formula check at
# 5 ppm (public 10); (3) the checkpoint is read with torch.load(weights_only=True) only: if that fails the part is
# skipped (DN_SKIPPED) and never falls back to unsafe unpickling; (4) a wall-clock budget, a fixed sampling seed, the
# encoder in fp32 (no bf16 autocast on a T4); (5) rank 1 never changes and lists stay <= 25. Any error keeps submission.csv.
DN_ON = True
DN_MODE = 'rank3+tail'
DN_INSERT_N = 1
DN_PPM = 5.0
DN_SAMPLES = 50
DN_BS = 32
DN_MAX_NEW_TOKENS = 96
DN_MAX_SECONDS = 2400
DN_SEED = 0


def _dn_skip(reason):
    print('DN_SKIPPED', reason, flush=True)


def _dn_run(work='/kaggle/working'):
    import glob, json, os, sys, time
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    t0 = time.time()
    left = _fw_left() if '_fw_left' in globals() else float('inf')
    budget = min(float(DN_MAX_SECONDS), left - 600.0)
    if budget < 300:
        return _dn_skip(f'session guard (seconds left {left:.0f})')
    hits = sorted(glob.glob('/kaggle/input/**/dnv1_best.pt', recursive=True), key=len)
    if not hits:
        return _dn_skip('dataset aideesis/casmi26-dn-model-v1 not attached')
    root = os.path.dirname(hits[0])
    for f in ('model_defs.py', 'merge_lib.py', 'bpe.json'):
        if not os.path.isfile(os.path.join(root, f)):
            return _dn_skip(f'{f} missing next to the checkpoint')
    import torch
    try:
        ck = torch.load(hits[0], map_location='cpu', weights_only=True)
        a, vocab, sd = ck['args'], ck['vocab'], ck['model']
        dim, heads, layers, ff = int(a['dim']), int(a['heads']), int(a['layers']), int(a['ff'])
    except Exception as e:
        return _dn_skip(f'safe checkpoint load failed: {type(e).__name__}: {str(e)[:300]}')
    try:
        from tokenizers import Tokenizer
    except Exception as e:
        return _dn_skip(f'tokenizers unavailable: {e!r}')
    sys.path.insert(0, root)
    try:
        from model_defs import PeakEmbedder, SpectrumEncoder, SmilesDecoder
        from merge_lib import merge_lists, neutral_mass
    finally:
        sys.path.remove(root)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    weak = _weak_group(work)
    test = pd.read_parquet(os.path.join(str(COMP), 'test.parquet'))
    test = test.assign(molecule_id=test.molecule_id.astype(str))
    q = test[test.molecule_id.isin(weak)].reset_index(drop=True)
    if not len(q):
        return _dn_skip(f'no weak-group spectra (weak={len(weak)})')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = Tokenizer.from_file(os.path.join(root, 'bpe.json'))
    inv = {v: k for k, v in tok.get_vocab().items()}
    pe, enc = PeakEmbedder(dim, 0.1), SpectrumEncoder(dim, heads, layers, ff, 0.1, 'gelu')
    dec = SmilesDecoder(dim, vocab, layers, heads, ff, 0.1, 'gelu')
    for pre, mod in (('pe.', pe), ('enc.', enc), ('dec.', dec)):
        mod.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)})
    pe, enc, dec = pe.to(dev).eval(), enc.to(dev).eval(), dec.to(dev).eval()
    torch.manual_seed(DN_SEED)

    rows = []
    for pmz, mzs, ints in zip(q.precursor_mz.values, q.ms2_mzs.values, q.ms2_normalized_intensities.values):
        m = np.asarray(mzs, dtype=np.float32); it = np.asarray(ints, dtype=np.float32)
        if len(m) == 0:
            m = np.array([pmz], np.float32); it = np.array([1.], np.float32)
        o = np.argsort(it)[::-1][:191]; m = m[o]; it = it[o]
        it = it / max(float(it.max()), 1e-9)
        rows.append((np.concatenate([[pmz], m]), np.concatenate([[2.0], it])))
    best = defaultdict(dict)
    done_spec, stop = 0, ''
    with torch.no_grad():
        for s in range(0, len(rows), DN_BS):
            if time.time() - t0 > budget:
                stop = 'budget'; break
            chunk = rows[s:s + DN_BS]
            L = max(len(r[0]) for r in chunk)
            mz = torch.zeros(len(chunk), L); iv = torch.zeros(len(chunk), L); mk = torch.zeros(len(chunk), L, dtype=torch.long)
            for i, (mm, ii) in enumerate(chunk):
                n = len(mm); mz[i, :n] = torch.as_tensor(mm); iv[i, :n] = torch.as_tensor(ii); mk[i, :n] = 1
            mz, iv, mk = mz.to(dev), iv.to(dev), mk.to(dev)
            try:
                h = enc(pe(mz, iv), mk)
                seqs, scores = dec.generate(h, mk, n_samples=DN_SAMPLES, max_new_tokens=DN_MAX_NEW_TOKENS)
            except Exception as e:
                stop = f'decode error {type(e).__name__}: {str(e)[:200]}'; break
            seqs, scores = seqs.cpu(), scores.float().cpu()
            for b in range(seqs.shape[0]):
                mid = q.molecule_id.values[s + b]
                for k in range(seqs.shape[1]):
                    ids = [int(t) for t in seqs[b, k, 1:]]
                    if 2 in ids:
                        ids = ids[:ids.index(2)]
                    smi = ''.join(inv.get(t, '') for t in ids if t not in (0, 1, 2))
                    mol = Chem.MolFromSmiles(smi) if smi else None
                    if mol is None:
                        continue
                    try:
                        key = Chem.MolToInchiKey(mol).split('-')[0]
                    except Exception:
                        continue
                    sc = float(scores[b, k])
                    if key and sc > best[mid].get(key, (-1e9, ''))[0]:
                        best[mid][key] = (sc, Chem.MolToSmiles(mol))
            done_spec += len(chunk)
    cands = {m: [smi for _, smi in sorted(v.values(), reverse=True)][:25] for m, v in best.items()}
    pd.DataFrame([{'molecule_id': m, 'smiles': ';'.join(v)} for m, v in cands.items()]).to_csv(os.path.join(work, 'dn_candidates.csv'), index=False)

    masses = defaultdict(list)
    for mid, pmz, ad in zip(q.molecule_id.values, q.precursor_mz.values, q.adduct.values):
        try:
            masses[mid].append(neutral_mass(pmz, ad))
        except Exception:
            pass
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    out, inserted, moved, rejected = [], 0, 0, 0
    for mid, base in zip(sub.molecule_id.astype(str).values, sub.smiles.values):
        c = cands.get(mid)
        if mid not in weak or not c or not str(base).strip():
            out.append(base); continue
        try:
            new = merge_lists(base, c, masses.get(mid, []), mode=DN_MODE, ppm=DN_PPM, max_slots=25, insert_n=DN_INSERT_N)
        except Exception:
            new = ''
        old_l, new_l = [t for t in str(base).split(';') if t], [t for t in str(new).split(';') if t]
        if not new_l or new_l == old_l:
            out.append(base); continue
        if new_l[0] != old_l[0] or len(new_l) > 25:
            rejected += 1; out.append(base); continue
        if set(new_l) - set(old_l):
            inserted += 1
        else:
            moved += 1
        out.append(';'.join(new_l))
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    assert all(x.split(';')[0] == y.split(';')[0] for x, y in zip(res.smiles, sub.smiles))
    sub.to_csv(os.path.join(work, 'submission_pre_dn.csv'), index=False)
    res.to_csv(sub_path + '.dn_tmp', index=False); os.replace(sub_path + '.dn_tmp', sub_path)
    print('[dn] applied:', json.dumps(dict(weak=len(weak), weak_spectra=len(q), spectra_decoded=done_spec, stop=stop or 'complete',
                                           molecules_with_candidates=len(cands), inserted=inserted, moved_to_rank3=moved,
                                           rejected_rank1_guard=rejected, changed=inserted + moved, ppm=DN_PPM,
                                           seconds=round(time.time() - t0, 1))), flush=True)
    print(f'DN inserted into {inserted} molecules (moved {moved})', flush=True)


if DN_ON:
    try:
        _dn_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('DN_SKIPPED failed in the scoring rerun: submission.csv kept', flush=True)
