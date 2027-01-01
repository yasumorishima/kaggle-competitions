# limix0101 — component LX: LimiX-16M in coxKR (01-01). Built with StableAI LimiX.
- `src/search1226/cv_limix.py`: LimiX-16M (stable-ai/LimiX-16M, Stable AI licence v1.0, sha256 ee6d6ae8…), inference code github.com/limix-ldm/LimiX at 61ede97 (Apache-2.0; the current code no longer reads the 16M checkpoint), no retrieval, no fine-tuning, target = own RMST pseudo-values standardised. Seeds 100-102; `eval_kr.py` rows limix / +limix.
- `evlx.tsv`: single C 0.648 / 0.640 / 0.635 (Kumo medium 0.649 / 0.648 / 0.638). In place of Kumo: 0.0000 / +0.0011 (mixed). **Added at w1: obs +0.0021 [+0.0017, +0.0028], w_equal_thirds +0.0027 [+0.0023, +0.0032]; shuffled control −0.0023 / −0.0036.** Passes.
- Kernel `kernels/coxKRL` (dataset yasunorim/nv-limix), runs on Kaggle in about 14 min.
