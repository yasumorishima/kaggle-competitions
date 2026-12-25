# one training fold, inner 3-fold C: linear CoxPrior vs + pairwise products of the top-k linear columns (ridge lam)
exec(open(__file__.replace('z_inter1.py', 'z_onefold.py')).read().split("print('linear'")[0])
import itertools
def make(lam, k):
    class M:
        def fit(s, X_, t_, e_):
            b = L.CoxPrior(pen, sg, m0).fit(X_, t_, e_).beta
            s.top = np.argsort(-np.abs(b[:X_.shape[1]]))[:k]; s.pairs = list(itertools.combinations(s.top, 2))
            Z = s.z(X_); s.mu, s.sd = Z.mean(0), Z.std(0) + 1e-9
            k2 = len(s.pairs)
            s.m = L.CoxPrior(np.r_[pen, np.full(k2, lam)], np.r_[sg, np.zeros(k2)], np.r_[m0, np.zeros(k2)]).fit(np.hstack([X_, (Z - s.mu) / s.sd]), t_, e_)
            return s
        def z(s, X_): return np.column_stack([X_[:, i] * X_[:, j] for i, j in s.pairs])
        def predict(s, X_): return s.m.predict(np.hstack([X_, (s.z(X_) - s.mu) / s.sd]))
    return lambda X_, t_, e_: M().fit(X_, t_, e_)
print('linear', inner(lambda X_, t_, e_: L.CoxPrior(pen, sg, m0).fit(X_, t_, e_)))
for k in (8, 15):
    for lam in (0.5, 2, 8, 32):
        print('k', k, 'lam', lam, inner(make(lam, k)), flush=True)
