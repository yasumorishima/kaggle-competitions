# ---------------------------------------------------------------- component RB: published trial-cohort contrast (12-26)
# Outside information (not in the 75 table columns): the RIBECCA phase IIIb trial of ribociclib + letrozole
# (NCT03096847, results posted on ClinicalTrials.gov = US public domain) reports PFS Kaplan-Meier estimates by cohort:
#   cohort A (1st line, postmenopausal / men, n 307): 73.1 / 61.9 / 54.5 % at weeks 24 / 48 / 72
#   cohort B1 (1st line, pre/perimenopausal, n 26):     67.0 / 58.7 / 49.6 %
#   cohort B2 (pretreated for advanced disease, n 154): 63.8 / 47.5 / 39.3 %
# Conditional on being progression-free at week 24 (all our patients are past Day 99), the B2-vs-A contrast is
# log(-log(39.3/63.8) / -log(54.5/73.1)) = 0.50 (B1 vs A: 0.03). The registry training set has only 27 such patients
# (2.4 %), while a letrozole trial of this kind has about 1/3; coxN's implied B2 contrast on the registry is 0.27-0.33.
# B2 flag = any prior regimen with PTMEDSET == 3 (setting other than adjuvant / neoadjuvant; a documented column,
# masked drug classes are not used). Calibration: coxN's score (own-4 rank sum + 2 x TabPFN rank, ranks within the
# scored rows) has a Cox slope of 0.294 per unit on the registry (out-of-fold, seeds 100-102, fixed before measuring).
# On the unlabelled rows of the stratum, delta = 0.50 / 0.294 - (mean score of B2 - mean score of the rest) is added to
# the B2 rows (clipped to [0, 0.50 / 0.294]); fewer than 5 rows on either side -> the registry gap 1.05 is used.
# All code own (numpy / pandas).
RB_SLOPE, RB_TGT_B2, RB_FALLBACK = 0.294, 0.50, 1.05
RB_TGT_PRE, RB_FALLBACK_PRE = 0.03, 0.56


def rb_flags(base, prior_med):
    ids = base['USUBJID'].values
    pm = prior_med if 'PTMEDSET' in prior_med else pd.DataFrame(columns=['USUBJID', 'PTMEDSET'])
    b2 = np.isin(ids, pm.loc[pd.to_numeric(pm['PTMEDSET'], errors='coerce') == 3, 'USUBJID'].values)
    pre = (pd.to_numeric(base['MENOSTAT'], errors='coerce') == 1).values & ~b2
    return b2, pre


def rb_shift(S, b2, pre=None):
    """S: coxN score of the rows of one stratum (ranks within those rows); returns the shifted score and a log dict."""
    S = np.asarray(S, float).copy(); info = {}
    nb, nr = int(b2.sum()), int((~b2).sum())
    gap = S[b2].mean() - S[~b2].mean() if (nb >= 5 and nr >= 5) else RB_FALLBACK
    d = float(np.clip(RB_TGT_B2 / RB_SLOPE - gap, 0.0, RB_TGT_B2 / RB_SLOPE)); S[b2] += d
    info['b2'] = (nb, round(float(gap), 3), round(d, 3))
    if pre is not None:
        ref = ~b2 & ~pre; npre, nref = int(pre.sum()), int(ref.sum())
        gp = S[pre].mean() - S[ref].mean() if (npre >= 5 and nref >= 5) else RB_FALLBACK_PRE
        dp = float(np.clip(RB_TGT_PRE / RB_SLOPE - gp, -0.5 / RB_SLOPE, 0.5 / RB_SLOPE)); S[pre] += dp
        info['pre'] = (npre, round(float(gp), 3), round(dp, 3))
    return S, info
