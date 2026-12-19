# ntl11 (yasunorim, kaggle-notes #26, 12-19): own lab-proxy likelihood features.
#   python3 build.py probe   -> kernels/ntl11/probe (yasunorim/ntl11-lik-probe: GPU T4 x2, no internet, no submission)
import json, sys, pathlib
here = pathlib.Path(__file__).parent
which = sys.argv[1] if len(sys.argv) > 1 else "probe"
lib = (here / "ours_lik.py").read_text()
if which == "probe":
    body = (here / "probe_main.py").read_text()
    main = ("# ntl11 probe launcher (yasunorim, kaggle-notes #26): writes the own module, then runs the probe.\n"
            "import os\nos.makedirs('/kaggle/tmp/ntl11', exist_ok=True)\n"
            f"open('/kaggle/tmp/ntl11/ours_lik.py', 'w').write({lib!r})\n" + body)
    d = here / "probe"; d.mkdir(exist_ok=True); (d / "main.py").write_text(main)
    meta = {"id": "yasunorim/ntl11-lik-probe", "title": "ntl11-lik-probe", "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",
            "enable_internet": False, "dataset_sources": ["yasunorim/ntl-pool-v19"], "competition_sources": ["name-that-llm"],
            "kernel_sources": [],
            "model_sources": ["shelterw/glm/Transformers/glm-4-9b-0414/1", "alexchilton/llama-3-1-8b-base/Transformers/default/1",
                              "qwen-lm/qwen-3/Transformers/4b-base/1", "qwen-lm/qwen-3/Transformers/8b/1"]}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d)
