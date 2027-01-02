# tp0102 — TabPFN v2 on top of coxKRLS3, with the own RMST target; seeds 100-102.
- Two checkpoints were measured: the default checkpoint (tpr) and the alternative checkpoint 2noar4o2 (tp2n).
- Both are from Prior-Labs/TabPFN-v2-reg, Prior Labs License 1.1. The v2_default file is byte-identical to the default.
- Single C: tpr 0.6357, tp2n 0.6341.
- Adding at weight 1: tpr obs −0.0002, w_eq −0.0002; tp2n −0.0002 / −0.0003 (3/3 negative).
- The shuffled controls land within ±0.001. Neither checkpoint helps: Kumo and LimiX already cover what TabPFN added.
- TabPFN 2.5 / 2.6 / 3 / 3.5 are non-commercial, so they are not used.
