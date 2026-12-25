# ---------------------------------------------------------------- component PL: linear smoothed-concordance member (own)
# Hypothesis (written before the paired measurement, 12-25): the own linear members fit the Cox partial likelihood (or a
# Weibull likelihood); the score is Harrell's C. Adding curvature (P-splines) or pairwise products did not raise the
# inner-fold C of the linear Cox (12-25, gamcox.py), so the signal is close to linear-additive and the open lever is how
# the linear weights are fitted. A linear score fitted to the logistic loss over Harrell's comparable pairs (same
# columns, the same published-prior centre and sign bounds as the own Cox, started from the Cox fit) weights the pairs the
# way the metric does. On one training fold its inner 3-fold C was 0.6316 against 0.6285 for the Cox (4 penalty values
# tried). The penalty multiplier is chosen by inner 3-fold C inside each training fold, never on validation rows.
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _cidx(t, e, r):
    M = (e[:, None] == 1) & (t[:, None] < t[None, :])
    d = r[:, None] - r[None, :]
    return float(((d > 0) + 0.5 * (d == 0))[M].sum() / max(M.sum(), 1))


class PairLinear:
    """beta = argmin mean_{(i,j): e_i=1, t_i<t_j} log(1+exp(-(x_i-x_j)'beta)) + sum(mult*pen*(beta-m0)^2), sign bounds sg.
    mult=None: chosen from MULTS by inner 3-fold C on the training rows (rng seed fixed). init: a fitted Cox beta."""
    MULTS = (0.03, 0.1, 0.3, 1.0)

    def __init__(self, pen, sg, m0, cox_cls=None, mult=None, seed=0):
        self.pen, self.sg, self.m0 = np.asarray(pen, float), np.asarray(sg, float), np.asarray(m0, float)
        self.cox_cls, self.mult, self.seed = cox_cls, mult, seed

    def _fit1(self, X, t, e, mult):
        M = ((e[:, None] == 1) & (t[:, None] < t[None, :])).astype(float); npair = max(M.sum(), 1.0)
        l2, m0 = self.pen * mult, self.m0

        def f(b):
            eta = X @ b; d = eta[:, None] - eta[None, :]
            loss = (M * np.logaddexp(0, -d)).sum() / npair
            g = -M * expit(-d); de = (g.sum(1) - g.sum(0)) / npair
            r = b - m0
            return loss + np.sum(l2 * r * r), X.T @ de + 2 * l2 * r
        bounds = [(0, None) if v > 0 else (None, 0) if v < 0 else (None, None) for v in self.sg]
        x0 = self.cox_cls(self.pen, self.sg, m0).fit(X, t, e).beta if self.cox_cls is not None else m0
        return minimize(f, x0, jac=True, method='L-BFGS-B', bounds=bounds).x

    def fit(self, X, t, e):
        mult = self.mult
        if mult is None:
            fold = np.random.default_rng(self.seed).permutation(len(t)) % 3; sc = {}
            for m in self.MULTS:
                cs = []
                for k in range(3):
                    a, b = fold != k, fold == k
                    cs.append(_cidx(t[b], e[b], X[b] @ self._fit1(X[a], t[a], e[a], m)))
                sc[m] = float(np.mean(cs))
            mult = max(sc, key=sc.get); self.inner = sc
        self.mult_ = mult
        self.beta = self._fit1(X, t, e, mult)
        return self

    def predict(self, X):
        return X @ self.beta
