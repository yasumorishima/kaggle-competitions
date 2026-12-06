# ===== dnv (ours, 12-06): does aideesis's de novo model carry information on labelled molecules? =====
# VALIDATION ONLY (no submission). Batch TPU machine, used for its CPU cores only (no accelerator code).
# Data: the 400 held-out molecules of e3v-tpu400 (aryanawasthiteykik/casmi26-e180-not-in-train, seed 0, structures NOT in
# train.parquet; answers = e3v-tpu400's val_truth.csv), their timsTOF spectra (<= 3 per molecule, the 10 test adducts) read
# again from that dataset, and e3v-tpu400's final lists (i512fwfc lineage, not today's k521an2st) as "our top-25".
# Model: dataset aideesis/casmi26-dn-model-v1, read with torch.load(weights_only=True) ONLY; the generation path is the one of
# kernels/e3/ours_dn.py (fp32, 50 samples, 96 tokens, fixed seed), run by worker processes (dnv_worker.py, written below).
import glob, json, math, os, subprocess, sys, time
t_start = time.time()
BUDGET_S = 2 * 3600          # decoding wall clock
SAMPLES, MAX_NEW_TOKENS, BS, SEED = 50, 96, 8, 0
TADD = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
OUT = '/kaggle/working'
RES = dict(status='not run', notes=[
    'Training data caveat: the DN author describes the model as trained on about 1.39M CASMI26 spectra excluding enveda-180 '
    '(dataset description, not verified). Our validation molecules are enveda-180 structures that are NOT in train.parquet '
    '(casmi26-e180-not-in-train), so they are not in the competition train file; whether the author used any other source '
    'that contains them cannot be checked from here.',
    'Validation molecules are enveda-180 (Enamine-like screening compounds), not natural products; the hidden test may differ.',
    'Exact match = first InChIKey block of RDKit MolToInchiKey (the metric also canonicalises tautomers; small differences possible).',
    '"Our top-25" = e3v-tpu400 final lists (i512fwfc lineage, 12-04), not the k521an2st lists of the 12-06 submission.'])


def finish(status):
    RES['status'] = status
    RES['seconds_total'] = round(time.time() - t_start, 1)
    json.dump(RES, open(os.path.join(OUT, 'dnv_result.json'), 'w'), indent=1)
    print('DNV_RESULT', json.dumps(RES), flush=True)


def find(pat):
    h = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True), key=len)
    return h[0] if h else None


# --- environment
try:
    from rdkit import Chem  # noqa: F401
except Exception:
    tag = 'cp%d%d' % sys.version_info[:2]
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True) if tag in os.path.basename(w)]
    if whl:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], check=False)
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
import numpy as np
import pandas as pd
RES['rdkit'] = rdBase.rdkitVersion
RES['cpu_count'] = os.cpu_count()
try:
    import tokenizers
    RES['tokenizers'] = 'ok ' + getattr(tokenizers, '__version__', '?')
except Exception as e:
    RES['tokenizers'] = f'import failed: {e!r}'
print('tokenizers:', RES['tokenizers'], '| cpus', RES['cpu_count'], '| rdkit', RES['rdkit'], flush=True)

ckp = find('dnv1_best.pt')
if not ckp:
    print('DN_SKIPPED dataset aideesis/casmi26-dn-model-v1 not attached', flush=True); finish('DN_SKIPPED: dataset missing')
else:
    ROOT = os.path.dirname(ckp)
    import torch
    RES['torch'] = torch.__version__
    try:
        ck = torch.load(ckp, map_location='cpu', weights_only=True)
        a = ck['args']
        RES['ckpt'] = dict(safe_load='ok', keys=sorted(ck.keys()), args={k: a[k] for k in ('dim', 'heads', 'layers', 'ff') if k in a},
                           vocab=int(ck['vocab']), n_tensors=len(ck['model']))
        del ck
        ok = True
    except Exception as e:
        print(f'DN_SKIPPED safe checkpoint load failed: {type(e).__name__}: {str(e)[:400]}', flush=True)
        RES['ckpt'] = dict(safe_load=f'failed: {type(e).__name__}: {str(e)[:400]}')
        ok = False
    if ok and not RES['tokenizers'].startswith('ok'):
        print('DN_SKIPPED tokenizers unavailable', flush=True); ok = False
    if not ok:
        finish('DN_SKIPPED')

if RES['status'] == 'not run':
    sys.path.insert(0, ROOT)
    from merge_lib import merge_lists, neutral_mass, formula_ok
    sys.path.remove(ROOT)
    # --- labelled molecules and spectra
    truth = pd.read_csv(find('val_truth.csv'), dtype=str)
    ho = pd.read_parquet(find('e180_not_in_train.parquet'))
    ho = ho[ho.ik14.isin(set(truth.ik14)) & ho.adduct.isin(TADD)]
    ho = ho.sample(frac=1.0, random_state=0).groupby('ik14', sort=True).head(3)
    mid_of = dict(zip(truth.ik14, truth.molecule_id))
    ho = ho.assign(molecule_id=ho.ik14.map(mid_of))
    tkey, tform, tmass = {}, {}, {}
    for m, s, k in zip(truth.molecule_id, truth.smiles, truth.ik14):
        mol = Chem.MolFromSmiles(s)
        tkey[m] = {k} | ({Chem.MolToInchiKey(mol).split('-')[0]} if mol is not None else set())
        tform[m] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ''
    masses = {}
    for m, pmz, ad in zip(ho.molecule_id, ho.precursor_mz, ho.adduct):
        masses.setdefault(m, []).append(neutral_mass(pmz, ad))
    pos = ho.assign(p=ho.adduct.str.endswith('+')).groupby('molecule_id').p.all().to_dict()
    RES['data'] = dict(molecules=int(truth.molecule_id.nunique()), with_spectra=int(ho.molecule_id.nunique()), spectra=int(len(ho)),
                       source='e3v-tpu400 val_truth.csv + aryanawasthiteykik/casmi26-e180-not-in-train (seed 0)')
    print('data', RES['data'], flush=True)

    # --- our lists and the weak group (STRAT's rule on e3v-tpu400's files)
    wdir = os.path.dirname(find('val_truth.csv'))
    rd = lambda n: dict(pd.read_csv(os.path.join(wdir, n), dtype=str, keep_default_na=False).iloc[:, :2].values) if os.path.exists(os.path.join(wdir, n)) else {}
    sub = rd('submission.csv')
    try:
        lm = pd.read_parquet(os.path.join(wdir, 'frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
        pr, cur, ref = rd('submission_pre_apex_extlib.csv'), rd('submission_pre_uniq.csv'), rd('submission_before_vt.csv')
        r1 = lambda s: s.split(';')[0]
        weak = set()
        for m, x in sub.items():
            x0 = ref.get(m, x)
            if not lm.get(m, 0.0) >= 0.825 and r1(pr.get(m, x0)) == r1(cur.get(m, x0)) and bool(pos.get(m, False)):
                weak.add(m)
        RES['weak_group'] = dict(size=len(weak), note='STRAT rule on e3v-tpu400 files (library_max from its evidence table)')
    except Exception as e:
        weak = None
        RES['weak_group'] = dict(error=repr(e))
    _k14 = {}

    def k14(s):
        if s not in _k14:
            mol = Chem.MolFromSmiles(s) if s else None
            try:
                _k14[s] = Chem.MolToInchiKey(mol).split('-')[0] if mol is not None else ''
            except Exception:
                _k14[s] = ''
        return _k14[s]

    def rank_of(lst, m):
        for i, s in enumerate(lst):
            if k14(s) in tkey[m]:
                return i + 1
        return 0
    base_rank = {m: rank_of([t for t in sub.get(m, '').split(';') if t], m) for m in truth.molecule_id}

    # --- decode in worker processes
    ncpu = os.cpu_count() or 4
    nw = max(1, min(24, ncpu // 8))
    thr = max(1, ncpu // nw)
    rows = [[m, float(p), list(map(float, z)), list(map(float, i))] for m, p, z, i in zip(ho.molecule_id, ho.precursor_mz, ho.mzs, ho.intensities)]
    order = sorted(range(len(rows)), key=lambda j: rows[j][0])
    deadline = time.time() + BUDGET_S
    open(os.path.join(OUT, 'dnv_worker.py'), 'w').write(WORKER_SRC)
    procs = []
    for w in range(nw):
        job = dict(shard=w, root=ROOT, threads=thr, seed=SEED + w, bs=BS, samples=SAMPLES, max_new_tokens=MAX_NEW_TOKENS,
                   deadline=deadline, spectra=[rows[j] for j in order[w::nw]])
        jp = os.path.join(OUT, f'dnv_job{w}.json')
        json.dump(job, open(jp, 'w'))
        env = dict(os.environ, OMP_NUM_THREADS=str(thr), MKL_NUM_THREADS=str(thr))
        procs.append((jp, subprocess.Popen([sys.executable, '-I', os.path.join(OUT, 'dnv_worker.py'), jp], env=env)))
    print(f'workers {nw} x {thr} threads, spectra {len(rows)}, budget {BUDGET_S}s', flush=True)
    best, wres = {}, []
    for jp, p in procs:
        p.wait()
        if p.returncode != 0 or not os.path.exists(jp + '.out.json'):
            wres.append(dict(job=os.path.basename(jp), returncode=p.returncode)); continue
        r = json.load(open(jp + '.out.json'))
        for m, d in r.pop('best').items():
            bm = best.setdefault(m, {})
            for k, v in d.items():
                if k in bm:
                    bm[k][2] += v[2]
                    if v[0] > bm[k][0]:
                        bm[k][0] = v[0]
                else:
                    bm[k] = v
        wres.append(r)
        os.remove(jp)
    RES['workers'] = wres
    done = sum(r.get('done', 0) for r in wres); samples = sum(r.get('samples', 0) for r in wres); valid = sum(r.get('valid', 0) for r in wres)
    dec_s = sum(r.get('decode_s', 0.0) for r in wres)
    RES['decode'] = dict(spectra_decoded=done, spectra_total=len(rows), stops=sorted({r.get('stop', '?') for r in wres if 'stop' in r}),
                         worker_seconds_per_spectrum=round(dec_s / max(done, 1), 2), wall_seconds=round(time.time() - (deadline - BUDGET_S), 1),
                         samples=samples, valid_smiles_rate=round(valid / max(samples, 1), 4))

    # --- metrics
    def stats(ids):
        ids = [m for m in ids if m in best]
        n = len(ids)
        if not n:
            return dict(molecules=0)
        c = dict(molecules=n)
        vs = sum(e[2] for m in ids for e in best[m].values())
        c['valid_samples'] = vs
        c['correct_formula_sample_rate'] = round(sum(e[2] for m in ids for e in best[m].values() if e[3] == tform[m]) / max(vs, 1), 4)
        for ppm in (5, 10):
            c[f'mass_{ppm}ppm_sample_rate'] = round(sum(e[2] for m in ids for e in best[m].values()
                                                        if any(abs(e[4] - x) <= abs(x) * ppm * 1e-6 for x in masses.get(m, []))) / max(vs, 1), 4)
        top1 = sum(1 for m in ids if max(best[m].items(), key=lambda kv: kv[1][0])[0] in tkey[m])
        anyb = [m for m in ids if any(k in tkey[m] for k in best[m])]
        c['exact_top1'] = top1; c['exact_top1_rate'] = round(top1 / n, 4)
        c['exact_any_beam'] = len(anyb); c['exact_any_beam_rate'] = round(len(anyb) / n, 4)
        c['exact_any_not_in_our_top25'] = sum(1 for m in anyb if base_rank[m] == 0)
        c['exact_any_in_our_top25_below_rank3'] = sum(1 for m in anyb if base_rank[m] > 3)
        # the candidate the insertion would use: best score whose mass passes 5 ppm (merge_lib.formula_ok)
        for ppm in (5, 10):
            hit = 0; new_hit = 0
            for m in ids:
                cands = [e[1] for k, e in sorted(best[m].items(), key=lambda kv: -kv[1][0])]
                first = next((s for s in cands if any(formula_ok(s, x, ppm) for x in masses.get(m, []))), None)
                if first is not None and k14(first) in tkey[m]:
                    hit += 1; new_hit += base_rank[m] == 0
            c[f'insert_candidate_exact_{ppm}ppm'] = hit; c[f'insert_candidate_exact_{ppm}ppm_not_in_top25'] = new_hit
        # simulated insertion into our lists (ours_dn.py rule: rank3+tail, 1 insert, rank 1 kept)
        for ppm in (5, 10):
            before = after = 0.0; up = down = 0
            for m in ids:
                old = [t for t in sub.get(m, '').split(';') if t]
                cands = [e[1] for k, e in sorted(best[m].items(), key=lambda kv: -kv[1][0])][:25]
                try:
                    new = [t for t in merge_lists(';'.join(old), cands, masses.get(m, []), mode='rank3+tail', ppm=float(ppm), max_slots=25, insert_n=1).split(';') if t]
                except Exception:
                    new = old
                if not new or not old or new[0] != old[0]:
                    new = old
                r0, r1_ = rank_of(old, m), rank_of(new, m)
                rr0 = 1.0 / r0 if r0 else 0.0; rr1 = 1.0 / r1_ if r1_ else 0.0
                before += rr0; after += rr1; up += rr1 > rr0; down += rr1 < rr0
            c[f'sim_insert_{ppm}ppm'] = dict(mrr_before=round(before / n, 4), mrr_after=round(after / n, 4),
                                             delta_molecule_equiv=round(after - before, 3), up=up, down=down)
        return c

    allm = list(truth.molecule_id)
    RES['all'] = stats(allm)
    if weak is not None:
        RES['weak'] = stats([m for m in allm if m in weak])
        RES['nonweak'] = stats([m for m in allm if m not in weak])
    RES['our_lists'] = dict(truth_in_top25=sum(1 for m in allm if base_rank[m] > 0), truth_rank1=sum(1 for m in allm if base_rank[m] == 1))
    finish('ok' if done else 'no spectra decoded')
