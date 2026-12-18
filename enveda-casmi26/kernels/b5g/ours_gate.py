"""ours_gate: molecule-level features of b5's library-gated hit (own code, b5g). Shared by gate_fit.py (offline fit)
and the b5g kernel (inlined by build.py), so the fitted model sees the same columns in both places."""
import numpy as np

# hit_nlib / n_iso_spec / nspec / mz / pos are left out: on np-examples the true hits carry ~180 library spectra
# (famous compounds), an artifact the hidden class 1 need not share (with them OOF AUC 0.86, without 0.79).
GATE_FEATS = ["libmax", "lib2", "gap12", "n_lib07", "n_lib05", "ncand", "hit_pred_rank", "pred_gap",
              "hit_ll_rank", "ll_gap", "hit_ana_rank", "ana_gap", "best_other_lib"]


def gate_feats(lib, pred, ll, ana, nlib, nspec, adduct, mz):
    """lib, pred (gate-free fused score), ll (fp2 log-likelihood), ana (analog), nlib (own library spectra per
    candidate): arrays over the molecule's window candidates. Returns (hit index, feature list in GATE_FEATS order)."""
    lib, pred, ll, ana, nlib = (np.asarray(x, float) for x in (lib, pred, ll, ana, nlib))
    h = int(np.argmax(lib))
    o = np.arange(len(lib)) != h
    srt = np.sort(lib)[::-1]
    s2 = srt[1] if len(srt) > 1 else 0.0

    def gap(v):
        return float(v[h] - (v[o].max() if o.any() else v[h]))

    f = dict(libmax=srt[0], lib2=s2, gap12=srt[0] - s2, n_lib07=int((lib >= 0.7).sum()), n_lib05=int((lib >= 0.5).sum()),
             hit_nlib=int(nlib[h]), ncand=len(lib), nspec=nspec, mz=mz,
             hit_pred_rank=int((pred > pred[h]).sum()), pred_gap=gap(pred),
             hit_ll_rank=int((ll > ll[h]).sum()), ll_gap=gap(ll),
             hit_ana_rank=int((ana > ana[h]).sum()), ana_gap=gap(ana),
             best_other_lib=float(lib[o].max()) if o.any() else 0.0,
             n_iso_spec=int(((nlib > 0) & o).sum()), pos=int("+" in adduct))
    return h, [float(f[k]) for k in GATE_FEATS]
