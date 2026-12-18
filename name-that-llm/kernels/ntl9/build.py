# ntl9 (yasunorim, kaggle-notes #26, 12-18): own Qwen3-1.7B LoRA reader fine-tuned on the Open Pool v19 (data only).
#   python3 build.py train -> kernels/ntl9/train (yasunorim/ntl-qlr-train, GPU T4, no internet, no submission)
import json, re, pathlib
here = pathlib.Path(__file__).parent
fam = (here.parent / "ntl6" / "ours_famev.py").read_text()
pin = "import hashlib, json\n" + re.search(r"N_V19 = .*?\n", fam).group(0) + re.search(r"PREFIX_SHA = .*?\n", fam).group(0) \
      + re.search(r"_COLS = \[.*?\]\n", fam, re.S).group(0) + re.search(r"def _ordered_sha\(df\):.*?return d\.hexdigest\(\)\n", fam, re.S).group(0)
main = "# --- pin of the Open Pool v19 (from kernels/ntl6/ours_famev.py) ---\n" + pin + "\n" + (here / "qlr_train.py").read_text()
d = here / "train"; d.mkdir(exist_ok=True); (d / "main.py").write_text(main)
meta = {"id": "yasunorim/ntl-qlr-train", "title": "ntl-qlr-train", "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",
        "enable_internet": False, "dataset_sources": ["crtproduction/name-that-llm-open-pool"],
        "competition_sources": ["name-that-llm"], "kernel_sources": [],
        "model_sources": ["qwen-lm/qwen-3/Transformers/1.7b-base/1"]}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d)
