# ---------------------------------------------------------------- nvlib_n3: nvlib_n2 + the trial-like training subset (coxN3)
# Component Y adds no column. Rows of the trial stratum (STUDYTYPE 1) are ranked by a second copy of coxN2 (own 4 members
# + TabPFN RMST member) trained only on the training patients who look like trial patients: first ECOG <= 1, no
# chemotherapy partner (THERAPY4 = 0; meaning stated in the data description), ECOG, questionnaire and vital-sign records
# present. Same subset as the trial proxy P1 used in every paired test since 12-19. No masked column is read here.
from nvlib_n2 import *          # noqa: F401,F403
import numpy as np


def trial_like(F):
    """boolean mask over the rows of a build_features frame"""
    return ((F['ecog_ECOG_first'] <= 1) & (F['THERAPY4'] == 0) & F['ecog_n'].notna() & F['qs_n'].notna()
            & F['vs_n'].notna()).values
