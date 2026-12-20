"""Local tool: how often is a held-out truth inside the public virtual tier (ishankarnick/casmi26-vt0) window?

    python vt_probe.py VT_DIR TRUTH_CSV OUT_CSV [ppm=10]

VT_DIR: vt_mass.npy, vt_off.npy, vt_pc.npy (downloaded); vt_smiles.npy is read by HTTP ranges (only the windows).
TRUTH_CSV: molecule_id, key (InChIKey14), smiles. Writes per molecule: window size, truth in window, its pc flag.
Never part of a kernel.
"""
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
VT, TRUTH, OUT = sys.argv[1:4]
PPM = float(dict(a.split("=") for a in sys.argv[4:]).get("ppm", 10))
URL = "https://www.kaggle.com/api/v1/datasets/download/ishankarnick/casmi26-vt0/vt_smiles.npy"
HDR = 128
mass = np.load(VT + "/vt_mass.npy", mmap_mode="r")
off = np.load(VT + "/vt_off.npy", mmap_mode="r")
pc = np.load(VT + "/vt_pc.npy", mmap_mode="r")


def fetch(lo, hi):
    a, b = int(off[lo]), int(off[hi])
    if b <= a:
        return []
    raw = subprocess.run(["curl", "-sSL", "-r", f"{HDR + a}-{HDR + b - 1}", URL], capture_output=True, check=True).stdout
    assert len(raw) == b - a, (len(raw), b - a)
    return [raw[int(off[i]) - a:int(off[i + 1]) - a].decode() for i in range(lo, hi)]


def k14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else ""


t = pd.read_csv(TRUTH)
rows = []
for r in t.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    M = ExactMolWt(m)
    lo, hi = np.searchsorted(mass, [M * (1 - PPM * 1e-6), M * (1 + PPM * 1e-6)])
    sm = fetch(lo, hi)
    keys = [k14(s) for s in sm]
    j = keys.index(r.key) if r.key in keys else -1
    rows.append((r.molecule_id, r.key, M, hi - lo, j >= 0, int(pc[lo + j]) if j >= 0 else -1))
    if len(rows) % 25 == 0:
        print(len(rows), "in window", sum(x[4] for x in rows), flush=True)
o = pd.DataFrame(rows, columns=["molecule_id", "key", "M", "window", "in_vt", "pc"])
o.to_csv(OUT, index=False)
print("molecules", len(o), "window median", o.window.median(), "p90", o.window.quantile(0.9),
      "truth in VT", int(o.in_vt.sum()), "of which not in PubChem (pc 0)", int((o.pc == 0).sum()))
