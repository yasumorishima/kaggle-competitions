# dualfp (coder057/casmi26-exp420-0521-an2-dualfp-sdr v1, cell 37 lines inside the fw cell, unchanged, dedented 12 spaces)
import torch as _torch
from rdkit import Chem as _Chem
from rdkit.Chem import MACCSkeys as _MACCS, rdFingerprintGenerator as _rdFG
_nn_gen = _rdFG.GetMorganGenerator(radius=2, fpSize=512)
_nn_dev = 'cuda' if _torch.cuda.is_available() else 'cpu'

def _nn_dualfp_unlocked(cands, ice_m, gl_m):
    if len(cands) < 4:
        return cands
    ice_d = ice_m if isinstance(ice_m, dict) else {}
    gl_d = gl_m if isinstance(gl_m, dict) else {}
    ice_v = [float(ice_d.get(s)) if ice_d.get(s) is not None else 0.0 for s in cands]
    gl_v = [float(gl_d.get(s)) if gl_d.get(s) is not None else 0.0 for s in cands]
    if max(ice_v) <= 0.0 and max(gl_v) <= 0.0:
        return cands
    fps = []
    for s in cands:
        mol = _Chem.MolFromSmiles(s)
        if mol is None:
            fps.append([0.0] * 679)
        else:
            m_fp = list(_nn_gen.GetFingerprintAsNumPy(mol).astype('float32'))
            mac_fp = [float(x) for x in _MACCS.GenMACCSKeys(mol).ToBitString()]
            fps.append(m_fp + mac_fp)
    F = _torch.tensor(fps, dtype=_torch.float32, device=_nn_dev)
    F = F / F.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ice_t = _torch.tensor(ice_v, dtype=_torch.float32, device=_nn_dev)
    gl_t = _torch.tensor(gl_v, dtype=_torch.float32, device=_nn_dev)
    ice_z = ((ice_t - ice_t.mean()) / ice_t.std().clamp(min=1e-4)).clamp(-3.0, 3.0)
    gl_z = ((gl_t - gl_t.mean()) / gl_t.std().clamp(min=1e-4)).clamp(-3.0, 3.0)
    agree = _torch.minimum(ice_z, gl_z)
    attn = _torch.softmax((F @ F.T) / 0.15, dim=-1) @ (0.5 * ice_z + 0.5 * gl_z)
    base_r = _torch.tensor([1.0 / (i + 1) for i in range(len(cands))], dtype=_torch.float32, device=_nn_dev)
    score = base_r + 0.06 * agree + 0.04 * attn
    order = sorted(range(len(cands)), key=lambda i: float(score[i].item()), reverse=True)
    return [cands[i] for i in order]
