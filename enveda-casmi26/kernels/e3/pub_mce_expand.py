# ===== Stage-1 V2 Expansion (MultiCE V2 400k+ Index + Biotrans Analogs) BEFORE ICE+GL =====
import os, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, MACCSkeys, rdChemReactions, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

_t0_s1 = time.time()
try:
    _USE_POOL, _USE_ANALOGS = True, False
    _work = Path(ROOT) if 'ROOT' in globals() else Path('/kaggle/working')
    _sub_path = _work / 'submission.csv'
    _sub_df = pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
    _col = 'smiles' if 'smiles' in _sub_df.columns else 'predicted_smiles'
    _is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    _test_hits = sorted([p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))
    _test_df = pd.read_parquet(_test_hits[0])
    _te_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in _test_df.groupby('molecule_id', sort=False)}

    _lib_max = {}
    _ev_path = _work / 'frozen_candidate_evidence.parquet'
    if _ev_path.is_file():
        _ev = pd.read_parquet(_ev_path, columns=['molecule_id', 'library_max'])
        _lib_max = _ev.groupby('molecule_id')['library_max'].max().to_dict()

    _mce_ckpt = next(Path('/kaggle/input').rglob('multice_v2.pt'))
    MAX_PEAKS = 80
    ADDUCT_MAP = {"[M+H]+": 0, "[M-H]-": 1, "[M+Na]+": 2, "[M+NH4]+": 3, "[M+HCOO]-": 4, "[M+CH2O2-H]-": 4, "[M-H2O+H]+": 5, "[M+Cl]-": 6}
    ADDUCT_DELTA = {"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M+HCOO]-": 44.998201, "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402, "[M-H2O+H]+": -17.003289}

    class MultiCEV2(nn.Module):
        def __init__(self, d_model=384):
            super().__init__()
            self.pk_proj = nn.Linear(4, d_model)
            self.add_emb = nn.Embedding(10, d_model)
            self.mode_emb = nn.Embedding(2, d_model)
            self.ce_proj = nn.Linear(2, d_model)
            enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=768, dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
            self.spec_head = nn.Sequential(nn.Linear(d_model, 256), nn.LayerNorm(256))
            self.fp_head = nn.Linear(d_model, 2215)
            self.mol_proj = nn.Sequential(nn.Linear(2215, 768), nn.LayerNorm(768), nn.SiLU(), nn.Linear(768, 256), nn.LayerNorm(256))
            self.logit_scale = nn.Parameter(torch.tensor(np.log(16.0)))
        def encode_spectrum(self, pk, add_id, mode_id, ce, prec):
            cls_tok = (self.add_emb(add_id) + self.mode_emb(mode_id) + self.ce_proj(torch.stack([ce, prec], dim=-1))).unsqueeze(1)
            x = torch.cat([cls_tok, self.pk_proj(pk)], dim=1)
            pad_mask = torch.cat([torch.zeros((pk.size(0), 1), dtype=torch.bool, device=pk.device), pk[:, :, 3] == 0], dim=1)
            h = self.encoder(x, src_key_padding_mask=pad_mask)[:, 0]
            return F.normalize(self.spec_head(h), dim=-1), self.fp_head(h)
        def encode_mol(self, fp):
            return F.normalize(self.mol_proj(fp), dim=-1)

    _mce = MultiCEV2().to(_dev); _mce.load_state_dict(torch.load(_mce_ckpt, map_location=_dev)['state_dict']); _mce.eval()

    def _pk(mzs, ints, prec_mz):
        arr = np.zeros((MAX_PEAKS, 4), dtype=np.float32)
        if mzs is None or ints is None or len(mzs) == 0: return arr
        mz = np.asarray(mzs, dtype=np.float32); it = np.asarray(ints, dtype=np.float32)
        it = it / max(float(it.max()), 1e-12)
        ord_i = np.argsort(-it)[:MAX_PEAKS]; mz, it = mz[ord_i], it[ord_i]; n = len(mz)
        arr[:n, 0] = mz / 1000.0; arr[:n, 1] = np.sqrt(it)
        arr[:n, 2] = np.clip((float(prec_mz) - mz) / 1000.0, -0.2, 1.0); arr[:n, 3] = 1.0
        return arr

    def _ce(ce_ev):
        if ce_ev is None or (hasattr(ce_ev, '__len__') and len(ce_ev) == 0): return 30.0
        try:
            vals = [float(x) for x in ce_ev if np.isfinite(x)]
            return float(np.mean(vals)) if vals else 30.0
        except Exception:
            return 30.0

    if _USE_POOL:
        _masses = np.load(next(Path('/kaggle/input').rglob('np_masses_v2.npy')))
        _embs = np.load(next(Path('/kaggle/input').rglob('np_embs_v2.npy')))
        _smis = np.load(next(Path('/kaggle/input').rglob('np_smiles_v2.npy')), allow_pickle=True)

    _BIOTRANS = [
        (+15.994915, rdChemReactions.ReactionFromSmarts("[c,C;H1,H2,H3:1]>>[*:1][OH]")),
        (-15.994915, rdChemReactions.ReactionFromSmarts("[*:1][OH]>>[*:1]")),
        (+14.015650, rdChemReactions.ReactionFromSmarts("[O,N;H1:1]>>[*:1]C")),
        (-14.015650, rdChemReactions.ReactionFromSmarts("[O,N:1]C>>[*:1]")),
        (+18.010565, rdChemReactions.ReactionFromSmarts("[C:1]=[C:2]>>[*:1]([OH])[*:2]")),
        (-18.010565, rdChemReactions.ReactionFromSmarts("[C:1]([OH])[C;H1,H2:2]>>[*:1]=[*:2]")),
        (+42.010565, rdChemReactions.ReactionFromSmarts("[O,N;H1:1]>>[*:1]C(=O)C")),
    ]
    if _USE_ANALOGS:
        _comp_dir = Path(COMP) if 'COMP' in globals() else Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra')
        _tr_pq = _comp_dir / 'train.parquet' if (_comp_dir / 'train.parquet').is_file() else next(p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda' in str(p).lower())
        _pf = pq.ParquetFile(_tr_pq)
        _ref_df = pd.concat([
            _pf.read_row_group(_gi, columns=['normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
            for _gi in range(min(6, _pf.num_row_groups))
        ], ignore_index=True).dropna(subset=['normalized_smiles', 'precursor_mz']).drop_duplicates('normalized_smiles').reset_index(drop=True)
        _ref_nms = np.array([float(r.precursor_mz) - ADDUCT_DELTA.get(str(r.adduct), 1.007276 if r.ionization_mode == 'positive' else -1.007276) for r in _ref_df.itertuples(index=False)], dtype=np.float64)
        _ord_ref = np.argsort(_ref_nms)
        _ref_nms = _ref_nms[_ord_ref]; _ref_smis = _ref_df['normalized_smiles'].values[_ord_ref]
        _ref_mzs = _ref_df['ms2_mzs'].values[_ord_ref]; _ref_its = _ref_df['ms2_normalized_intensities'].values[_ord_ref]

    def _fast_mc(qmz, qit, rmz, rit, shift):
        if len(qmz) == 0 or len(rmz) == 0: return 0.0
        d0 = np.abs(qmz[:, None] - rmz[None, :]).min(axis=1) <= 0.02
        ds = np.abs(qmz[:, None] - (rmz + shift)[None, :]).min(axis=1) <= 0.02
        return float(qit[d0 | ds].sum())

    _new_preds, _n_exp, _n_add = [], 0, 0
    with torch.no_grad():
        for _row in _sub_df.itertuples(index=False):
            _mid = str(_row.molecule_id); _raw = str(getattr(_row, _col)); _sep = ';' if ';' in _raw else ' '
            _cands = [s for s in _raw.split(_sep) if s]
            if _mid not in _te_by_mid or (not _is_rerun and _n_exp >= 12):
                _new_preds.append(_raw); continue
            _rows = _te_by_mid[_mid]
            _obs_nm = float(np.median([float(r.precursor_mz) - ADDUCT_DELTA.get(str(r.adduct), 1.007276 if r.ionization_mode == 'positive' else -1.007276) for r in _rows]))
            _pks = torch.tensor(np.stack([_pk(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz) for r in _rows]), device=_dev)
            _aids = torch.tensor([ADDUCT_MAP.get(str(r.adduct), 7) for r in _rows], dtype=torch.long, device=_dev)
            _mids = torch.tensor([1 if r.ionization_mode == 'positive' else 0 for r in _rows], dtype=torch.long, device=_dev)
            _ces = torch.tensor([_ce(r.collision_energy_ev)/100.0 for r in _rows], dtype=torch.float32, device=_dev)
            _precs = torch.tensor([float(r.precursor_mz)/1000.0 for r in _rows], dtype=torch.float32, device=_dev)
            _se, _ = _mce.encode_spectrum(_pks, _aids, _mids, _ces, _precs)
            _qe = F.normalize(_se.mean(dim=0, keepdim=True), dim=-1).cpu().numpy()[0]

            _injected = []
            if _USE_POOL:
                _tol = max(0.015, _obs_nm * 15e-6)
                _lo = int(np.searchsorted(_masses, _obs_nm - _tol, side='left'))
                _hi = int(np.searchsorted(_masses, _obs_nm + _tol, side='right'))
                if _hi > _lo:
                    _sims = _embs[_lo:_hi].astype(np.float32) @ _qe
                    _pool_order = np.argsort(-_sims, kind='stable')
                    if len(_cands) <= 1:
                        _pool_order = [i for i in _pool_order if str(_smis[_lo+i]) not in set(_cands)][:15]
                    else:
                        _pool_order = _pool_order[:15]
                    _injected.extend([str(_smis[_lo + idx]) for idx in _pool_order])

            if _USE_ANALOGS and _lib_max.get(_mid, 0.0) < 0.80:
                _qmz = np.asarray(_rows[0].ms2_mzs, dtype=np.float64); _qit = np.asarray(_rows[0].ms2_normalized_intensities, dtype=np.float64)
                _qit = _qit / max(float(_qit.sum()), 1e-12); _analogs = []
                for _delta, _rxn in _BIOTRANS:
                    _tnm = _obs_nm - _delta; _t2 = max(0.015, _tnm * 15e-6)
                    _l2 = int(np.searchsorted(_ref_nms, _tnm - _t2, side='left'))
                    _h2 = int(np.searchsorted(_ref_nms, _tnm + _t2, side='right'))
                    if _h2 <= _l2: continue
                    _nb = []
                    for _ni in range(_l2, min(_h2, _l2 + 12)):
                        _mc = _fast_mc(_qmz, _qit, np.asarray(_ref_mzs[_ni], dtype=np.float64), np.asarray(_ref_its[_ni], dtype=np.float64), _delta)
                        if _mc >= 0.40: _nb.append((_mc, str(_ref_smis[_ni])))
                    _nb.sort(reverse=True)
                    for _, _nsmi in _nb[:3]:
                        _nm = Chem.MolFromSmiles(_nsmi)
                        if _nm is None: continue
                        for _prod in _rxn.RunReactants((_nm,)):
                            try:
                                _pm = _prod[0]; Chem.SanitizeMol(_pm)
                                if abs(rdMolDescriptors.CalcExactMolWt(_pm) - _obs_nm) <= max(0.015, _obs_nm * 15e-6):
                                    _analogs.append(Chem.MolToSmiles(_pm, isomericSmiles=False))
                            except Exception: pass
                if _analogs:
                    _analogs = list(dict.fromkeys(_analogs))[:32]
                    _afps, _va = [], []
                    for _as in _analogs:
                        _am = Chem.MolFromSmiles(_as)
                        if _am is not None:
                            _fp2 = AllChem.GetMorganFingerprintAsBitVect(_am, 2, nBits=2048); _mac = MACCSkeys.GenMACCSKeys(_am)
                            _a1 = np.zeros(2048, dtype=np.float32); DataStructs.ConvertToNumpyArray(_fp2, _a1)
                            _a2 = np.zeros(167, dtype=np.float32); DataStructs.ConvertToNumpyArray(_mac, _a2)
                            _afps.append(np.concatenate([_a1, _a2])); _va.append(_as)
                    if _afps:
                        _asims = _mce.encode_mol(torch.tensor(np.stack(_afps), device=_dev)).cpu().numpy() @ _qe
                        _injected.extend([_va[i] for i in np.argsort(-_asims, kind='stable')[:8]])

            _existing = set(_cands[:40])
            _fresh = [s for s in dict.fromkeys(_injected) if s not in _existing]
            if _fresh:
                _n_exp += 1; _n_add += len(_fresh)
                _merged = list(dict.fromkeys(_cands[:12] + _cands[12:25] + _fresh[:15] + _cands[25:]))
                _new_preds.append(_sep.join(_merged))
            else:
                _new_preds.append(_raw)

    if _is_rerun or globals().get("MCE_DIAGNOSTIC_COMMIT", True):
        _sub_df[_col] = _new_preds
        _sub_df.to_csv(_sub_path, index=False)
    print(f"[Stage1 V2 Expand pool={_USE_POOL} analogs={_USE_ANALOGS}] expanded={_n_exp}, added={_n_add}, rerun={_is_rerun}, elapsed={time.time()-_t0_s1:.1f}s", flush=True)
except Exception as _e:
    import traceback; traceback.print_exc()
    print(f"[Stage1 V2 Expand] fallback: {_e}", flush=True)
