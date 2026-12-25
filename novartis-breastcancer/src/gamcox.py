# ---------------------------------------------------------------- component Z: additive penalised-spline Cox (own code)
# Hypothesis (written before measuring, 12-25): the own linear members (Cox, Weibull) assume log-linear effects; the GBDT
# and the forest catch non-linear shapes only as noisy steps (alone 0.605-0.623). The big gain of the TabPFN member says
# shapes matter. An additive Cox with a smooth curve per continuous column (P-spline, second-difference penalty) keeps
# the linear part exactly as the own Cox (published-prior centre, sign constraints, A5 penalties) and adds only the
# curvature, shrunk to 0. Outside the training range the curve is held flat (no extrapolation of the bend), which should
# move to the trial rows no worse than the linear Cox. The curvature penalty is chosen inside each training fold
# (inner 3-fold C), never on the validation rows. No masked column gets a meaning here; columns are numbered inputs.
import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import rankdata


def _bspline_basis(x, lo, hi, nb, deg=3):
    """cubic B-spline basis with nb functions and equally spaced knots on [lo, hi]; x is clamped to [lo, hi]."""
    nint = nb - deg
    inner = np.linspace(lo, hi, nint + 1)
    h = inner[1] - inner[0]
    knots = np.concatenate([lo - h * np.arange(deg, 0, -1), inner, hi + h * np.arange(1, deg + 1)])
    xc = np.clip(x, lo, hi)
    B = BSpline.design_matrix(xc, knots, deg, extrapolate=True).toarray()
    return B


class SplineExpand:
    """Adds, for every continuous standardized column, the penalised (non-linear) part of a P-spline in its
    Demmler-Reinsch form: Z = B U_+, penalty lambda * eig_+ (diagonal). With equally spaced knots the null space of
    the second-difference penalty is exactly {constant, linear}, so the linear column itself stays as it was."""
    def __init__(self, nb=8, min_unique=10, q=(0.01, 0.99)):
        self.nb, self.min_unique, self.q = nb, min_unique, q

    def fit(self, X):
        self.terms = []
        D = np.diff(np.eye(self.nb), 2, axis=0)
        ev, U = np.linalg.eigh(D.T @ D)
        keep = ev > 1e-8
        self.ev, self.U = ev[keep], U[:, keep]
        for j in range(X.shape[1]):
            x = X[:, j]
            if len(np.unique(x)) < self.min_unique:
                continue
            lo, hi = np.quantile(x, self.q)
            if hi - lo < 1e-6:
                continue
            Z = _bspline_basis(x, lo, hi, self.nb) @ self.U
            self.terms.append((j, lo, hi, Z.mean(0), Z.std(0) + 1e-12))
        return self

    def transform(self, X):
        out = [X]
        for j, lo, hi, mu, sd in self.terms:
            out.append((_bspline_basis(X[:, j], lo, hi, self.nb) @ self.U - mu) / sd)
        return np.hstack(out)

    def penalty(self, lam):
        """per-column L2 weights for the added columns (columns were divided by sd, so the weight scales by sd^2)."""
        return np.concatenate([lam * self.ev * sd ** 2 for _, _, _, _, sd in self.terms]) if self.terms else np.zeros(0)


def _cidx(t, e, r):
    o = np.argsort(t, kind='stable'); t, e, r = t[o], e[o], r[o]
    num = den = 0.0
    for i in np.where(e == 1)[0]:
        m = t > t[i]
        den += m.sum(); num += (r[i] > r[m]).sum() + 0.5 * (r[i] == r[m]).sum()
    return num / den if den else 0.5


class GamCox:
    """CoxPrior on [X, Z]; linear part keeps (pen, signs, m0); spline part centred at 0 with lambda * eig penalties.
    lam=None: choose lambda from LAMS by inner 3-fold C on the training rows (seed fixed)."""
    LAMS = (300.0, 3e3, 3e4, 3e5)

    def __init__(self, cox_cls, pen, signs, m0, lam=None, nb=8, seed=0):
        self.cox_cls, self.pen, self.signs, self.m0 = cox_cls, np.asarray(pen, float), np.asarray(signs, float), np.asarray(m0, float)
        self.lam, self.nb, self.seed = lam, nb, seed

    def _fit1(self, X, t, e, lam):
        se = SplineExpand(self.nb).fit(X)
        Xa = se.transform(X); k = Xa.shape[1] - X.shape[1]
        pen = np.concatenate([self.pen, se.penalty(lam)])
        sg = np.concatenate([self.signs, np.zeros(k)]); m = np.concatenate([self.m0, np.zeros(k)])
        return se, self.cox_cls(pen, sg, m).fit(Xa, t, e)

    def fit(self, X, t, e):
        lam = self.lam
        if lam is None:
            rng = np.random.default_rng(self.seed); fold = rng.permutation(len(t)) % 3
            sc = {}
            for l in self.LAMS:
                cs = []
                for f in range(3):
                    tr, va = fold != f, fold == f
                    se, m = self._fit1(X[tr], t[tr], e[tr], l)
                    cs.append(_cidx(t[va], e[va], m.predict(se.transform(X[va]))))
                sc[l] = float(np.mean(cs))
            lam = max(sc, key=sc.get); self.inner = sc
        self.lam_ = lam
        self.se, self.m = self._fit1(X, t, e, lam)
        return self

    def predict(self, X):
        return self.m.predict(self.se.transform(X))
