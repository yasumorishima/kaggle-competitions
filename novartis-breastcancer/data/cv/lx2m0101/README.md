# lx2m0101 — LimiX-2M as a fourth pretrained member on the coxKRLS base (01-01). Built with StableAI LimiX.
- LimiX-2M (stable-ai/LimiX-2M, Stable AI licence v1.0, same terms as 16M, sha256 16f385d5…), no retrieval (retrieval is GPU-only in the 61ede97 code), RMST target standardised; `cv_limix.py` with NV_LXCK=LimiX-2M.ckpt; `eval_krls.py` (base = coxKRLS).
- `evlx2.tsv`: single C 0.627-0.639. Added at w1: obs +0.0003 [0.0000, +0.0006], w_eq −0.0002 [−0.0007, +0.0005]; shuffled control −0.0011 / −0.0012. Does not help. Not submitted.
