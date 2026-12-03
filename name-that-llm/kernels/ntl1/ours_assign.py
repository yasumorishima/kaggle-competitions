# ==== ours (yasunorim, kaggle-notes #25): one model per recovered prompt group ====
# Train has exactly one passage per model per prompt (149 of 150 prompts carry all 18 models). The pipeline above already
# recovers prompt groups for the test (infer.py: Qwen3-Embedding groups, agglomerative, capped at 18 rows; saved by our one
# line as /kaggle/working/ours_gte.npy) but uses them only as features; its Sinkhorn step balances the classes over the
# whole test set. Here, inside each group of 2..18 rows, the labels are re-dealt by a min-cost one-to-one assignment
# (Hungarian) on the final log-probabilities, with a bonus BETA for the label the later stages (GLM likelihood, sibling /
# typography / family rules) settled on, so those decisions move only where two rows of a group collide on one model.
# Any failure leaves submission.parquet exactly as written above.
import numpy as _np


def ours_assign(L, cur, G, beta=1.0, lo=2, hi=18):
    """L: (n, 18) log-scores, cur: (n,) current label index, G: (n,) group ids -> new label index (n,), groups used, rows changed."""
    from scipy.optimize import linear_sum_assignment
    L = _np.asarray(L, dtype=_np.float64)
    L = L - _np.logaddexp.reduce(L, axis=1, keepdims=True)
    S = L.copy()
    S[_np.arange(len(S)), cur] += beta
    new = cur.copy()
    used = 0
    for g in _np.unique(G):
        ii = _np.nonzero(G == g)[0]
        if not (lo <= len(ii) <= hi):
            continue
        r, c = linear_sum_assignment(-S[ii])
        new[ii[r]] = c
        used += 1
    return new, used, int((new != cur).sum())
