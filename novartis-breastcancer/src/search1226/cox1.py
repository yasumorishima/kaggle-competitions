import numpy as np
from scipy.optimize import minimize
def coxfit(X, t, e, l2=1e-4):
    X = np.asarray(X, float).reshape(len(t), -1); o = np.argsort(-t, kind='stable'); Xs, ts, es = X[o], t[o], e[o].astype(float)
    idx = np.searchsorted(-ts, -ts, side='right') - 1
    def f(b):
        eta = Xs @ b; m = eta.max(); w = np.exp(eta - m); cw = np.cumsum(w); cwx = np.cumsum(w[:, None] * Xs, 0)
        l = -(es * (eta - m - np.log(cw[idx]))).sum(); g = -(es[:, None] * (Xs - cwx[idx] / cw[idx][:, None])).sum(0)
        return l + l2 * b @ b, g + 2 * l2 * b
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method='BFGS'); return r.x, np.sqrt(np.diag(r.hess_inv))
