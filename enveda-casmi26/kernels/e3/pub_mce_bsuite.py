# ===== B-Suite V2 Post-ICE+GL (O2_OZ0517_POOL_V2) =====
import os, time, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

_t0_b = time.time()
try:
    _W_NEG, _W_MCE_R2, _DO_DEDUP = 0.45, 0.65, True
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

    N_BINS, MAX_MZ, MAX_PEAKS = 2048, 800.0, 80
    NEG_ADDUCT_VOCAB = {"[M-H]-": 0, "[M+HCOO]-": 1, "[M+CH2O2-H]-": 1, "[M+Cl]-": 2, "[M+CH3COO]-": 3}
    MCE_ADDUCT_MAP = {"[M+H]+": 0, "[M-H]-": 1, "[M+Na]+": 2, "[M+NH4]+": 3, "[M+HCOO]-": 4, "[M+CH2O2-H]-": 4, "[M-H2O+H]+": 5, "[M+Cl]-": 6}

    class ResBlock(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.fc1 = nn.Linear(d, d); self.ln1 = nn.LayerNorm(d)
            self.fc2 = nn.Linear(d, d); self.ln2 = nn.LayerNorm(d)
        def forward(self, x):
            h = F.silu(self.ln1(self.fc1(x)))
            h = self.ln2(self.fc2(F.dropout(h, 0.15, self.training)))
            return F.silu(x + h)

    class NegFwdV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.add_emb = nn.Embedding(8, 64)
            self.in_proj = nn.Sequential(nn.Linear(2215 + 64 + 1, 1536), nn.LayerNorm(1536), nn.SiLU())
            self.b1 = ResBlock(1536); self.b2 = ResBlock(1536)
            self.out = nn.Linear(1536, N_BINS)
        def forward(self, fp, add_id, ce):
            x = torch.cat([fp, self.add_emb(add_id), ce.unsqueeze(-1)], dim=-1)
            return F.normalize(F.softplus(self.out(self.b2(self.b1(self.in_proj(x))))), p=2, dim=-1)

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

    _neg_m = None
    if _W_NEG > 0:
        try:
            _neg_m = NegFwdV2().to(_dev); _neg_m.load_state_dict(torch.load(next(Path('/kaggle/input').rglob('neg_fwd_v2.pt')), map_location=_dev)['state_dict']); _neg_m.eval()
        except Exception as exc:
            print('[MCE fusion] Negative checkpoint unavailable:', repr(exc), flush=True)
            _neg_m = None
    _mce_m = None
    if _W_MCE_R2 > 0:
        _mce_m = MultiCEV2().to(_dev); _mce_m.load_state_dict(torch.load(next(Path('/kaggle/input').rglob('multice_v2.pt')), map_location=_dev)['state_dict']); _mce_m.eval()

    def _bin_v2(mzs, ints, prec_mz):
        vec = np.zeros(N_BINS, dtype=np.float32)
        if mzs is None or ints is None or len(mzs) == 0: return vec
        mz = np.asarray(mzs, dtype=np.float32); it = np.asarray(ints, dtype=np.float32)
        it = it / max(float(it.max()), 1e-12)
        for m, v in zip(mz, it):
            if v < 0.003: continue
            b1 = int(np.clip(m / MAX_MZ * 1023, 0, 1023)); vec[b1] = max(vec[b1], float(np.sqrt(v)))
            nl = float(prec_mz) - float(m)
            if 0.0 <= nl <= MAX_MZ:
                b2 = 1024 + int(np.clip(nl / MAX_MZ * 1023, 0, 1023)); vec[b2] = max(vec[b2], float(np.sqrt(v)))
        nrm = np.linalg.norm(vec)
        return vec / nrm if nrm > 1e-8 else vec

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

    _FP_C = {}
    def _fp2215(smi):
        if smi in _FP_C: return _FP_C[smi]
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            res = np.zeros(2215, dtype=np.float32)
        else:
            fp2 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048); mac = MACCSkeys.GenMACCSKeys(m)
            a1 = np.zeros(2048, dtype=np.float32); DataStructs.ConvertToNumpyArray(fp2, a1)
            a2 = np.zeros(167, dtype=np.float32); DataStructs.ConvertToNumpyArray(mac, a2)
            res = np.concatenate([a1, a2])
        _FP_C[smi] = res
        return res

    def _z(a):
        s = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        return (a - np.mean(a)) / s if np.isfinite(a).all() and s > 1e-8 else np.zeros_like(a)

    _taut = rdMolStandardize.TautomerEnumerator() if _DO_DEDUP else None
    _k14_c = {}
    _n_scored, _n_changed, _n_r1 = 0, 0, 0
    _audit = dict(scored=0, mce_scored=0, neg_scored=0, rescued_from_26_plus=0, rank1_changes=0, rows=[])
    _new_preds = []

    with torch.no_grad():
        for _row in _sub_df.itertuples(index=False):
            _mid = str(_row.molecule_id); _raw = str(getattr(_row, _col)); _sep = ';' if ';' in _raw else ' '
            _cands = [s for s in _raw.split(_sep) if s]
            if len(_cands) < 2 or _mid not in _te_by_mid or (not _is_rerun and _n_scored >= 60):
                _new_preds.append(_sep.join(_cands[:25])); continue
            _n_scored += 1
            _top25 = _cands[:40]
            _rows = _te_by_mid[_mid]
            _fps_t = torch.tensor(np.stack([_fp2215(s) for s in _top25]), device=_dev)
            _base = np.array([-np.log1p(i) for i in range(len(_top25))], dtype=np.float64)
            _score = _z(_base)
            _zn = None; _zm = None; _zf = None
            _has_neg = any(r.ionization_mode == 'negative' for r in _rows)

            if _W_NEG > 0 and _has_neg and _neg_m is not None:
                _neg_sims = np.zeros(len(_top25), dtype=np.float64); _nn = 0
                for r in _rows:
                    if r.ionization_mode == 'negative' and str(r.adduct) in NEG_ADDUCT_VOCAB:
                        _qs = _bin_v2(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
                        _na = torch.full((len(_top25),), NEG_ADDUCT_VOCAB.get(str(r.adduct), 4), dtype=torch.long, device=_dev)
                        _nc = torch.full((len(_top25),), _ce(r.collision_energy_ev)/100.0, dtype=torch.float32, device=_dev)
                        _neg_sims += _neg_m(_fps_t, _na, _nc).cpu().numpy() @ _qs
                        _nn += 1
                if _nn > 0:
                    _zn = _z(_neg_sims / _nn)
                    _score += _W_NEG * _zn
                    _audit["neg_scored"] += 1

            if _W_MCE_R2 > 0 and _mce_m is not None:
                _pks = torch.tensor(np.stack([_pk(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz) for r in _rows]), device=_dev)
                _aids = torch.tensor([MCE_ADDUCT_MAP.get(str(r.adduct), 7) for r in _rows], dtype=torch.long, device=_dev)
                _mids = torch.tensor([1 if r.ionization_mode == 'positive' else 0 for r in _rows], dtype=torch.long, device=_dev)
                _ces = torch.tensor([_ce(r.collision_energy_ev)/100.0 for r in _rows], dtype=torch.float32, device=_dev)
                _precs = torch.tensor([float(r.precursor_mz)/1000.0 for r in _rows], dtype=torch.float32, device=_dev)
                _se, _fp_logits = _mce_m.encode_spectrum(_pks, _aids, _mids, _ces, _precs)
                _qe = F.normalize(_se.mean(dim=0, keepdim=True), dim=-1).cpu().numpy()[0]
                _mce_sims = _mce_m.encode_mol(_fps_t).cpu().numpy() @ _qe
                _zm = _z(_mce_sims)
                # Auxiliary fingerprint head: soft Tanimoto, averaged over spectra.
                _prob = torch.sigmoid(_fp_logits).mean(dim=0)
                _inter = _fps_t @ _prob
                _soft_sim = (_inter / (_fps_t.sum(1) + _prob.sum() - _inter).clamp_min(1e-8)).cpu().numpy()
                _zf = _z(_soft_sim)
                _score += _W_MCE_R2 * _zm + 0.25 * _zf
                _audit['mce_scored'] += 1

            # Only accept leader changes if independent negative-forward and MCE evidence agree.
            _ord = [0] + sorted(range(1, len(_top25)), key=lambda i: (-_score[i], i))
            if _lib_max.get(_mid, 0.0) < 0.80 and _zn is not None and _zm is not None and _zf is not None:
                _j = int(np.argmax(_score))
                if (_j != 0 and _zn[_j]-_zn[0] >= 0.8 and _zm[_j]-_zm[0] >= 0.8
                        and _zf[_j] >= _zf[0] and _score[_j]-_score[0] >= 0.35):
                    _ord = [_j, 0] + [i for i in _ord if i not in (0, _j)]
            # Protect high-confidence library leaders and existing top 3 ordering.
            if _lib_max.get(_mid, 0.0) >= 0.80:
                _ord = list(range(min(3,len(_top25)))) + [i for i in _ord if i >= 3]
            _reordered = [_top25[i] for i in _ord] + _cands[40:]

            if _DO_DEDUP:
                _seen, _dedup = set(), []
                for _s in _reordered:
                    if _s not in _k14_c:
                        _m = Chem.MolFromSmiles(_s)
                        if _m is None: _k14_c[_s] = _s
                        else:
                            try:
                                Chem.RemoveStereochemistry(_m)
                                _k14_c[_s] = Chem.MolToInchiKey(_taut.Canonicalize(_m))[:14]
                            except Exception:
                                _k14_c[_s] = Chem.MolToSmiles(_m, isomericSmiles=False)
                    if _k14_c[_s] not in _seen:
                        _seen.add(_k14_c[_s]); _dedup.append(_s)
                _final = _dedup[:25]
            else:
                _final = _reordered[:25]

            _audit['scored'] += 1
            _outside = sum(s not in _cands[:25] for s in _final)
            _audit['rescued_from_26_plus'] += _outside
            if _final and _final[0] != _cands[0]: _audit['rank1_changes'] += 1
            if _final != _cands[:25]:
                _audit['rows'].append(dict(molecule_id=_mid, before_count=len(_cands), after_count=len(_final), outside_top25=_outside, rank1_changed=bool(_final and _final[0]!=_cands[0])))
                _n_changed += 1
                if _final[0] != _top25[0]: _n_r1 += 1
            _new_preds.append(_sep.join(_final))

    if _is_rerun or globals().get("MCE_DIAGNOSTIC_COMMIT", True):
        shutil.copy2(_sub_path, _work / 'submission_pre_mce_fusion.csv')
        _sub_df[_col] = _new_preds
        _tmp = _work / 'submission_mce_tmp.csv'
        _sub_df.to_csv(_tmp, index=False)
        os.replace(_tmp, _sub_path)
    _audit['rerun'] = _is_rerun
    _audit['neg_model_loaded'] = _neg_m is not None
    _audit['mce_model_loaded'] = _mce_m is not None
    (_work / 'mce_fusion_audit.json').write_text(json.dumps(_audit, indent=2))
    print('[MCE fusion]', {k:v for k,v in _audit.items() if k!='rows'}, flush=True)
    print(f"[O2_OZ0517_POOL_V2] scored={_n_scored}, changed={_n_changed}, r1_swaps={_n_r1}, rerun={_is_rerun}, elapsed={time.time()-_t0_b:.1f}s", flush=True)
except Exception as _e:
    import traceback; traceback.print_exc()
    print(f"[O2_OZ0517_POOL_V2] fallback: {_e}", flush=True)
