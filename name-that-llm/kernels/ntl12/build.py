# ntl12 (yasunorim, kaggle-notes #26, 12-19): GLM-5.3-Flash own-likelihood scorer.
#   python3 build.py probe          -> kernels/ntl12/probe (yasunorim/ntl12-flash-probe: T4 x2, no internet, no submission)
#   python3 build.py train ORDER    -> kernels/ntl12/train (yasunorim/ntl12-flash-train: all 2,699 train rows, one nibble order)
import json, sys, pathlib
here = pathlib.Path(__file__).parent
which = sys.argv[1] if len(sys.argv) > 1 else "probe"
lib = (here / "ours_glmflash.py").read_text()
body = (here / "probe_main.py").read_text().replace("MODE_PLACEHOLDER", which)
if which == "train": body = body.replace("ORDER_PLACEHOLDER", sys.argv[2])
main = ("# ntl12 launcher (yasunorim, kaggle-notes #26): writes the own module, then runs.\n"
        "import os\nos.makedirs('/kaggle/tmp/ntl12', exist_ok=True)\n"
        f"open('/kaggle/tmp/ntl12/ours_glmflash.py', 'w').write({lib!r})\n" + body)
d = here / which; d.mkdir(exist_ok=True); (d / "main.py").write_text(main)
slug = f"ntl12-flash-{which}"
meta = {"id": f"yasunorim/{slug}", "title": slug, "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",
        "enable_internet": False, "dataset_sources": ["l1ghtsource/glm53-flash-int4-g64-p1", "l1ghtsource/glm53-flash-int4-g64-p2",
                                                      "l1ghtsource/glm53-flash-int4-g64-p3"],
        "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d)
