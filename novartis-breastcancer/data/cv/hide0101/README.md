# hide0101 — component HD: train on a copy blanked at the ranked rows' extra blank rate (01-01)
- `src/search1226/cv_hide.py`, seed 100, coxKR's members (own 4 + Kumo Tabular medium x2). Simulation: 24 of 75 columns blanked at 50% in each validation fold; rates estimated from the fold as the kernel would (mean p 0.48-0.51).
- `h100.tsv`: clean fold 0.6498 / w_eq 0.6374; blanked fold without the copy 0.6488 / 0.6353; with the copy 0.6485 / 0.6340.
- Verdict: blanking costs only −0.0010 / −0.0021 (the members already tolerate blanks through median fill + flags + Kumo), and the copy does not recover it (−0.0003 / −0.0013). Does not help.
