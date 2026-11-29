# casmi26 icetune (yasunorim) -- B1: fine-tune ICEBERG's intensity model on enveda-180 (timsTOF) spectra.
# ICEBERG 2.1 (ms-pred, MIT; MassSpecGym checkpoint) as packaged by ahmedberatozer/casmi26-iceberg (runner, shim, wheels).
# Ours: the fragment generator (gen.pt) stays frozen; for each training spectrum the generator's DAG is predicted and the
# intensity model (inten.pt) is trained so its binned output matches the measured timsTOF spectrum (1 - cosine). No MAGMa.
# Check (paired, the same items before and after): 459 held-out structures not in train
# (aryanawasthiteykik/casmi26-e180-not-in-train, timsTOF, [M+H]+ / [M+Na]+), each ranked against up to 19 same-formula
# enveda-180 structures with the runner's own score (ice_ex_mean); MRR and the true candidate's similarity.
# Pass: MRR +0.02 and similarity +0.03, both with a bootstrap interval above 0.
# GPU, not TPU: the packaged wheels are cp312 (pinned image) and the shim's scatter ops change shape per batch (no XLA).
import os, sys, glob, json, time, math, random
import numpy as np, pandas as pd
T0 = time.time()
BUDGET_TRAIN_S = float(os.environ.get('ICT_TRAIN_S', 4.5 * 3600))
N_TRAIN = int(os.environ.get('ICT_N', 24000))
EPOCHS = int(os.environ.get('ICT_EP', 2))
LR = float(os.environ.get('ICT_LR', 3e-5))
BS = 24
OUT = '/kaggle/working'
rep = {'t': {}}
def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)
def save():
    json.dump(rep, open(os.path.join(OUT, 'report.json'), 'w'), indent=1, default=float)

PKG = os.path.dirname(sorted(glob.glob('/kaggle/input/**/ice_runner.py', recursive=True), key=len)[0])
sys.path.insert(0, PKG)
import ice_runner as IR
class _A: pkg = PKG; site = '/tmp/ice_site'; any_rdkit = False
rep['rdkit'] = IR.setup_env(_A, log)
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import ms_pred.common as common
from ms_pred import nn_utils
from ms_pred.iceberg import gen_model, inten_model, joint_model
MAXB = joint_model.MAX_BROKEN_BONDS
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); random.seed(0); np.random.seed(0)

ck = {f: torch.load(os.path.join(PKG, 'ckpt', f), map_location='cpu', weights_only=True) for f in ('gen.pt', 'inten.pt')}
gen = gen_model.FragGNN(**ck['gen.pt']['hyper_parameters']); gen.load_state_dict(ck['gen.pt']['state_dict'], strict=True)
inten = inten_model.IntenGNN(**ck['inten.pt']['hyper_parameters']); inten.load_state_dict(ck['inten.pt']['state_dict'], strict=True)
jm = joint_model.JointModel(gen, inten).to(dev)
hp = ck['inten.pt']['hyper_parameters']
rep['inten_hp'] = {k: hp.get(k) for k in ('loss_fn', 'binned_targs', 'embed_instrument', 'include_unshifted_mz', 'learning_rate')}
log('device', dev, 'inten hp', rep['inten_hp'], 'embed_instrument', jm.embed_instrument)
init_sd = {k: v.detach().clone().cpu() for k, v in inten.state_dict().items()}

# ---------------------------------------------------------------- data
comp = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)[0]
cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'ionization_mode', 'adduct', 'precursor_mz',
        'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']
import pyarrow.parquet as pq
tr = pq.read_table(comp, columns=cols, filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas()
log('enveda-180 rows', len(tr))
pool = tr.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']]
cov = tr[tr.adduct.isin(IR.COV) & (tr.ionization_mode.astype(str).str.lower().str.startswith('pos'))].copy()
def _ce(r):
    return IR.spectrum_ce({'ce_ev': r.collision_energy_ev, 'ce_orig': r.collision_energy_orig, 'ce_units': r.collision_energy_orig_units})
cov['ceb'] = [IR.ce_bucket(_ce(r)) for r in cov.itertuples()]
cov = cov[np.isfinite(cov.ceb)]
ho = pd.read_parquet(sorted(glob.glob('/kaggle/input/**/e180_not_in_train.parquet', recursive=True), key=len)[0])
ho = ho[ho.adduct.isin(IR.COV) & (ho['mode'] == 'positive')]
cov = cov[~cov.inchikey14.isin(set(ho.ik14))]
trn = cov.groupby('inchikey14', group_keys=False).apply(lambda g: g.sample(1, random_state=0))
trn = trn.sample(min(N_TRAIN, len(trn)), random_state=0).reset_index(drop=True)
rep['n_train'] = len(trn); rep['n_cov_structs'] = int(cov.inchikey14.nunique())
log('train spectra', len(trn), 'of covered structures', rep['n_cov_structs'])

BUCK = inten.inten_buckets.detach().to(dev)
def targ_binned(mz, it, prec):
    m, i = IR.clean_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec), 0.001, 512, 2.0)
    t = torch.zeros(len(BUCK), device=dev, dtype=torch.float32)
    if len(m):
        idx = torch.clamp(torch.bucketize(torch.tensor(m, device=dev, dtype=BUCK.dtype), BUCK, right=False), max=len(BUCK) - 1)
        t.index_add_(0, idx, torch.tensor(i, device=dev, dtype=torch.float32))
    return t

def canon(s):
    return common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(s)))

def forward_binned(smis, ces, adducts, instr):
    n = len(smis)
    with torch.no_grad():
        fp, rr = gen.predict_mol(root_smi=smis, collision_eng=ces, precursor_mz=[0.0] * n,
                                 instrument=[instr] * n if jm.embed_instrument else None, adduct=adducts, threshold=0.0,
                                 device=dev, max_nodes=100, canonical_root_smi=True)
    nf = fp['nfrags']; mx = torch.max(nf)
    im = torch.arange(n, device=dev).repeat_interleave(nf)
    rep_roots, _, __ = nn_utils.slice_batched_graph(rr, im)
    fm = nn_utils.pack_padded_tensor(fp['frags'], nf)
    fg = nn_utils.batched_mask_subgraph(rep_roots, nn_utils.pack_padded_tensor(fm, fp['natoms'].repeat_interleave(nf)), fm.sum(dim=-1))
    bb = fp['brokens']; nhs = fp['frag_form_vecs'][:, :, common.element_to_ind['H']]
    mo = torch.tensor([(common.ion2mass[a], -common.ELECTRON_MASS) if common.is_positive_adduct(a[-1]) else
                       (common.ion2mass[a], common.ELECTRON_MASS) for a in adducts], device=dev)[:, :, None] + \
         (torch.arange(MAXB * 2 + 1, device=dev)[None, None, :] - MAXB) * common.CHEM_MASSES[common.element_to_ind['H']].item()
    masses = fp['masses_no_adduct'][:, :mx, None, None] + mo[:, None, :, :]
    tt = lambda x: torch.tensor(x, device=dev, dtype=torch.float)  # noqa: E731
    out = inten.forward(fg, rr, im, nf, broken=bb, collision_engs=tt(ces), precursor_mzs=tt([0.0] * n),
                        adducts=tt([common.ion2onehot_pos[a] for a in adducts]),
                        instruments=tt([common.instrument2onehot_pos[instr]] * n) if jm.embed_instrument else None,
                        max_add_hs=bb[:, :mx], max_remove_hs=torch.min(bb, nhs)[:, :mx], masses=masses,
                        root_forms=fp['root_form_vec'], frag_forms=fp['frag_form_vecs'][:, :mx])
    return out['output_binned'][:, 0, :]

# ---------------------------------------------------------------- train
gen.eval()
for p in gen.parameters():
    p.requires_grad_(False)
opt = torch.optim.Adam([p for p in inten.parameters() if p.requires_grad], lr=LR)
rows = list(trn.itertuples())
ok_rows = []
for r in rows:
    try:
        ok, _ = IR.smiles_ok(r.normalized_smiles)
        if ok:
            ok_rows.append((canon(r.normalized_smiles), float(r.ceb), r.adduct, r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz))
    except Exception:
        pass
rep['n_train_ok'] = len(ok_rows); log('train rows after smiles check', len(ok_rows))
hist, step, stop = [], 0, False
t_tr = time.time()
for ep in range(EPOCHS):
    random.Random(ep).shuffle(ok_rows)
    inten.train()
    for b0 in range(0, len(ok_rows), BS):
        if time.time() - t_tr > BUDGET_TRAIN_S:
            stop = True; break
        bt = ok_rows[b0:b0 + BS]
        try:
            pred = forward_binned([x[0] for x in bt], [x[1] for x in bt], [x[2] for x in bt], 'QTOF')
            targ = torch.stack([targ_binned(x[3], x[4], x[5]) for x in bt])
            loss = (1 - torch.nn.functional.cosine_similarity(pred, targ, dim=-1, eps=1e-8)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(inten.parameters(), 1.0); opt.step()
            hist.append(float(loss)); step += 1
        except Exception as e:
            rep.setdefault('train_err', []).append(repr(e)[:200])
            if dev == 'cuda':
                torch.cuda.empty_cache()
        if step == 0 and len(rep.get('train_err', [])) >= 20:
            log('first 20 batches all failed:', rep['train_err'][:3]); save()
            raise SystemExit('training does not run')
        if step and step % 100 == 0:
            log(f'ep {ep} step {step} loss(100) {np.mean(hist[-100:]):.4f} first100 {np.mean(hist[:100]):.4f}')
            rep['loss_curve'] = [float(np.mean(hist[i:i + 100])) for i in range(0, len(hist), 100)]
            save()
    if stop:
        break
rep['steps'] = step; rep['t']['train'] = time.time() - t_tr; rep['train_err_n'] = len(rep.get('train_err', []))
ft_sd = {k: v.detach().clone().cpu() for k, v in inten.state_dict().items()}
torch.save({'hyper_parameters': ck['inten.pt']['hyper_parameters'], 'state_dict': ft_sd}, os.path.join(OUT, 'inten_ft.pt'))
log('saved inten_ft.pt after', step, 'steps'); save()

# ---------------------------------------------------------------- paired check (the runner's own scoring path)
inten.eval(); jm.eval()
IR._speed_patches()
ho['formula'] = [CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in ho.smiles]
byf = pool.groupby('molecular_formula').normalized_smiles.apply(list).to_dict()
mols = []
rng = random.Random(1)
for ik, g in ho.groupby('ik14'):
    f = g.formula.iloc[0]
    dec = [s for s in byf.get(f, []) if s != g.smiles.iloc[0]]
    if len(dec) < 1:
        continue
    rng.shuffle(dec)
    cands = [g.smiles.iloc[0]] + dec[:19]
    spectra = [{'mz': list(r.mzs), 'it': list(r.intensities), 'prec': float(r.precursor_mz), 'adduct': r.adduct,
                'mode': 'positive', 'instrument': 'timsTOF'} for r in g.itertuples()]
    mols.append((ik, cands, spectra))
rep['n_check'] = len(mols); log('check molecules (with >= 1 same-formula decoy)', len(mols))

def run_check(sd, tag):
    inten.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=True); inten.eval()
    P = IR.Predictor(jm, dev, 64, log)
    res = {}
    t = time.time()
    for ik, cands, spectra in mols:
        plan = IR.molecule_plan({'spectra': spectra})
        if not plan:
            continue
        P.predict(IR.molecule_jobs(plan, cands), time.time() + 3600)
        sc = IR.score_molecule(plan, cands, P.cache)
        v = [sc.get(c) for c in cands]
        if v[0] is None:
            continue
        others = [x for x in v[1:] if x is not None]
        rank = 1 + sum(x > v[0] for x in others) + 0.5 * sum(x == v[0] for x in others)
        res[ik] = (1.0 / rank, float(v[0]), len(others) + 1)
    rep['t']['check_' + tag] = time.time() - t
    log(tag, 'scored', len(res), 'MRR', np.mean([x[0] for x in res.values()]), 'sim', np.mean([x[1] for x in res.values()]))
    return res

r0 = run_check(init_sd, 'before'); r1 = run_check(ft_sd, 'after')
ks = sorted(set(r0) & set(r1))
d_mrr = np.array([r1[k][0] - r0[k][0] for k in ks]); d_sim = np.array([r1[k][1] - r0[k][1] for k in ks])
bs = np.random.default_rng(0).integers(0, len(ks), (2000, len(ks)))
ci = lambda d: [float(np.percentile(d[bs].mean(1), 2.5)), float(np.percentile(d[bs].mean(1), 97.5))]  # noqa: E731
rep['check'] = {'n_paired': len(ks), 'mrr_before': float(np.mean([r0[k][0] for k in ks])), 'mrr_after': float(np.mean([r1[k][0] for k in ks])),
                'd_mrr': float(d_mrr.mean()), 'd_mrr_ci95': ci(d_mrr), 'sim_before': float(np.mean([r0[k][1] for k in ks])),
                'sim_after': float(np.mean([r1[k][1] for k in ks])), 'd_sim': float(d_sim.mean()), 'd_sim_ci95': ci(d_sim),
                'top1_changed': int(sum((r0[k][0] == 1.0) != (r1[k][0] == 1.0) for k in ks)),
                'top1_gained': int(sum(r1[k][0] == 1.0 and r0[k][0] < 1.0 for k in ks)),
                'top1_lost': int(sum(r0[k][0] == 1.0 and r1[k][0] < 1.0 for k in ks)),
                'mean_cands': float(np.mean([r0[k][2] for k in ks]))}
rep['pass'] = bool(rep['check']['d_mrr'] >= 0.02 and rep['check']['d_mrr_ci95'][0] > 0 and rep['check']['d_sim'] >= 0.03 and rep['check']['d_sim_ci95'][0] > 0)
rep['t']['total'] = time.time() - T0
log('CHECK', json.dumps(rep['check']), 'pass', rep['pass']); save()
