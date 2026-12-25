# ---------------------------------------------------------------- component MI: regression imputation for the own members
# Hypothesis (written before measuring, 12-25): the trial rows have complete ECOG / questionnaire / vital-sign records,
# while in training 43-66% of the questionnaire values and changes are missing and get the training median. The linear
# members then learn the questionnaire coefficients from the minority with records, and the trial ranking leans on those
# coefficients far more than the registry ranking does. Filling a missing value from the patient's other columns
# (iterative Bayesian-ridge imputation, fitted on the training rows only) should give the value columns more usable
# rows and better coefficients, so the gain should show more on the trial-like proxy P1/P12 than on obs.
# Same interface as nvlib.Prep (missing flags kept, standardise, clip at +-5). Own code; the imputer is scikit-learn's.
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge


class MIPrep:
    """decorrelate=True (control): the imputer is fitted on training rows whose columns were permuted independently,
    so it has no cross-column information and fills roughly the mean; everything else identical."""
    def __init__(self, flags=True, seed=0, max_iter=10, decorrelate=False):
        self.use_flags, self.seed, self.max_iter, self.decorrelate = flags, seed, max_iter, decorrelate

    def fit(self, F):
        self.cols = [c for c in F.columns if F[c].nunique(dropna=True) > 1]
        self.flag = [c for c in self.cols if F[c].isna().mean() > 0.05] if self.use_flags else []
        A = F[self.cols].astype(float).values
        lo, hi = np.nanmin(A, 0), np.nanmax(A, 0)
        self.imp = IterativeImputer(estimator=BayesianRidge(), max_iter=self.max_iter, initial_strategy='median',
                                    random_state=self.seed, min_value=lo, max_value=hi, skip_complete=True)
        if self.decorrelate:
            rng = np.random.default_rng(self.seed)
            A = np.column_stack([A[rng.permutation(len(A)), j] for j in range(A.shape[1])])
        self.imp.fit(A)
        Z = self._raw(F)
        self.mu = Z.mean(0); self.sd = Z.std(0); self.sd[self.sd == 0] = 1
        return self

    def _raw(self, F):
        A = self.imp.transform(F.reindex(columns=self.cols).astype(float).values)
        M = F.reindex(columns=self.flag).isna().astype(float).values
        return np.hstack([A, M])

    def names(self):
        return list(self.cols) + [c + '_na' for c in self.flag]

    def transform(self, F):
        return np.clip((self._raw(F) - self.mu) / self.sd, -5, 5)
