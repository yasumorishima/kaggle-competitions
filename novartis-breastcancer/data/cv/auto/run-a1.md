# autocv run a1 (2026-12-20) ref=coxDE reps=3 seeds=100-102

d = paired difference vs the reference (mean over repeats) [patient-bootstrap 95% CI] verdict. P1/P2/P12 are PROXIES of the trial half, not the trial half.

| version | obs | d obs | d P1 | d P2 | d P12 | proxy score | Spearman vs ref | alarm |
|---|---|---|---|---|---|---|---|---|
| coxDE | 0.6379 | +0.0000 [+0.0000,+0.0000] ref | +0.0000 [+0.0000,+0.0000] ref | +0.0000 [+0.0000,+0.0000] ref | +0.0000 [+0.0000,+0.0000] ref | 0.6396 | 1.0000 | ok |
| cox0 | 0.6219 | -0.0160 [-0.0291,-0.0046] loss | -0.0115 [-0.0263,+0.0028] noise | -0.0151 [-0.0270,-0.0049] loss | -0.0096 [-0.0242,+0.0053] noise | 0.6268 | 0.8726 | ok |
| coxC | 0.6350 | -0.0029 [-0.0057,+0.0003] noise | -0.0019 [-0.0058,+0.0021] noise | -0.0036 [-0.0066,-0.0009] loss | -0.0032 [-0.0066,+0.0002] noise | 0.6364 | 0.9899 | ok |
| coxD | 0.6368 | -0.0011 [-0.0043,+0.0019] noise | -0.0011 [-0.0052,+0.0020] noise | -0.0012 [-0.0043,+0.0015] noise | -0.0009 [-0.0048,+0.0025] noise | 0.6385 | 0.9916 | ok |
| coxF | 0.6386 | +0.0007 [-0.0045,+0.0069] noise | -0.0008 [-0.0077,+0.0052] noise | +0.0025 [-0.0029,+0.0084] noise | +0.0023 [-0.0046,+0.0085] noise | 0.6410 | 0.9725 | ok |
| Fnf | 0.6389 | +0.0010 [-0.0032,+0.0065] noise | -0.0000 [-0.0065,+0.0063] noise | +0.0020 [-0.0019,+0.0065] noise | +0.0023 [-0.0031,+0.0074] noise | 0.6411 | 0.9767 | ok |
| opta1 | 0.6389 | +0.0010 [-0.0007,+0.0027] noise | +0.0006 [-0.0015,+0.0026] noise | +0.0010 [-0.0007,+0.0027] noise | +0.0004 [-0.0016,+0.0022] noise | 0.6402 | 0.9979 | ok |

noise width (split-to-split SD of the reference): {"obs": 0.0027, "P1": 0.004, "P2": 0.0025, "P12": 0.0035}
sanity: {"const": 0.5, "random": 0.4983}

Optuna: 20 trials (search pool 2/3, own seeds); base 0.628 best 0.6301 {"cox_l2": 0.3101316812274725, "prior_mult": 3.6161482872949025, "kappa": 0.950703058781823, "gb_rounds": 234, "gb_leaves": 8}; held-out confirmation {"obs": {"d": 0.0019, "lo": -0.002, "hi": 0.006}, "P2": {"d": 0.001, "lo": -0.0031, "hi": 0.0047}}

promotion: none
