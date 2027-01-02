# ts0102 — component TS: TabSTAR v1 (alana89/TabSTAR, CC BY 4.0; LoRA re-fit on the registry patients; own RMST pseudo-value target; 75 columns).
- Seed 100 only, on CPU (about 24 min per fold). Single C 0.6014 (the other pretrained members are 0.635-0.649).
- Adding it to coxKRLS3 gives obs −0.0013 and w_eq −0.0013 (shuffled control +0.0013 / +0.0039).
- Does not help; seeds 101-102 were not run.
- GPU kernel novartis-tscv v1 failed: transformers refused from_pretrained under a meta device context; not needed now.
