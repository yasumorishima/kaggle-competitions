# ktc0102 — Kumo Tabular medium with categorical column types (NV_KCAT=1: integer columns with 2-5 values = 38 of 75; rule fixed before measuring).
- Idea from the forum post t775231 ('tell it which columns are words and which are numbers').
- Single C 0.6392 (numerical-only kt_m ~0.645).
- On coxKRLS3, seeds 100-102: replacing kt_m: obs −0.0013, w_eq −0.0014 (3/3 negative). Adding at weight 1: −0.0003 / −0.0007. Does not help.
