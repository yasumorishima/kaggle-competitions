# autocv run a2 (2026-12-20) ref=coxDE reps=3 seeds=500-502

d = paired difference vs the reference (mean over repeats) [patient-bootstrap 95% CI] verdict. P1/P2/P12 are PROXIES of the trial half, not the trial half.

| version | obs | d obs | d P1 | d P2 | d P12 | proxy score | Spearman vs ref | alarm |
|---|---|---|---|---|---|---|---|---|
| coxDE | 0.6347 | +0.0000 [+0.0000,+0.0000] ref | +0.0000 [+0.0000,+0.0000] ref | +0.0000 [+0.0000,+0.0000] ref | +0.0000 [+0.0000,+0.0000] ref | 0.6361 | 1.0000 | ok |
| cox0 | 0.6224 | -0.0123 [-0.0249,+0.0006] noise | -0.0100 [-0.0257,+0.0050] noise | -0.0115 [-0.0220,+0.0019] noise | -0.0084 [-0.0229,+0.0086] noise | 0.6258 | 0.8757 | ok |
| coxC | 0.6310 | -0.0036 [-0.0067,-0.0004] loss | -0.0034 [-0.0071,+0.0008] noise | -0.0039 [-0.0070,-0.0009] loss | -0.0037 [-0.0079,+0.0002] noise | 0.6324 | 0.9896 | ok |
| coxD | 0.6340 | -0.0007 [-0.0038,+0.0022] noise | -0.0011 [-0.0052,+0.0020] noise | -0.0006 [-0.0034,+0.0022] noise | -0.0006 [-0.0040,+0.0032] noise | 0.6355 | 0.9921 | ok |
| coxF | 0.6369 | +0.0022 [-0.0034,+0.0085] noise | +0.0005 [-0.0070,+0.0063] noise | +0.0038 [-0.0019,+0.0098] noise | +0.0033 [-0.0038,+0.0105] noise | 0.6389 | 0.9725 | ok |
| Fnf | 0.6359 | +0.0013 [-0.0033,+0.0070] noise | -0.0013 [-0.0072,+0.0053] noise | +0.0023 [-0.0017,+0.0072] noise | +0.0016 [-0.0034,+0.0068] noise | 0.6376 | 0.9774 | ok |
| opta2 | 0.6354 | +0.0007 [-0.0007,+0.0022] noise | +0.0005 [-0.0013,+0.0022] noise | +0.0010 [-0.0004,+0.0027] noise | +0.0009 [-0.0007,+0.0028] noise | 0.6369 | 0.9978 | ok |

noise width (split-to-split SD of the reference): {"obs": 0.0041, "P1": 0.005, "P2": 0.0034, "P12": 0.0038}
sanity: {"const": 0.5, "random": 0.4983}

Optuna: 30 trials (search pool 2/3, own seeds); base 0.628 best 0.6301 {"cox_l2": 0.3101316812274725, "prior_mult": 3.6161482872949025, "kappa": 0.950703058781823, "gb_rounds": 234, "gb_leaves": 8}; held-out confirmation {"obs": {"d": 0.0019, "lo": -0.002, "hi": 0.006}, "P2": {"d": 0.001, "lo": -0.0031, "hi": 0.0047}}

promotion: none
