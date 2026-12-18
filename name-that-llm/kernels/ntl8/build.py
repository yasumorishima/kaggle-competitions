# ntl8 (yasunorim, kaggle-notes #26, 12-12): own DeBERTa-v3 reader fine-tuned on the Open Pool v19 (data only).
#   python3 build.py train  -> kernels/ntl8/train (yasunorim/ntl-dbt-train, TPU v5e-8 session, CPUs of the host, internet on,
#                              no submission; its output /kaggle/working/dbt is read by the ntl8 submission kernel)
#   python3 build.py sub DW -> kernels/ntl8/dbt (yasunorim/ntl8-dbt, CPU, no internet): ntl6-p18famev + DW * dbt reader
import json, sys, re, pathlib
mode = sys.argv[1]; assert mode in ("train", "sub")
here = pathlib.Path(__file__).parent
fam = (here.parent / "ntl6" / "ours_famev.py").read_text()
pin = "import hashlib, json\n" + re.search(r"N_V19 = .*?\n", fam).group(0) + re.search(r"PREFIX_SHA = .*?\n", fam).group(0) \
      + re.search(r"_COLS = \[.*?\]\n", fam, re.S).group(0) + re.search(r"def _ordered_sha\(df\):.*?return d\.hexdigest\(\)\n", fam, re.S).group(0)
src = (here / "dbt_train.py").read_text()
main = "# --- pin of the Open Pool v19 (from kernels/ntl6/ours_famev.py) ---\n" + pin + "\n" + src
if mode == "sub":
    import subprocess; DW = float(sys.argv[2])
    subprocess.run([sys.executable, str(here / "build_sub.py"), str(DW)], check=True); raise SystemExit(0)
d = here / mode; d.mkdir(exist_ok=True); (d / "main.py").write_text(main)
meta = {"id": "yasunorim/ntl-dbt-train", "title": "ntl-dbt-train", "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": True, "machine_shape": "TpuV5E8",
        "enable_internet": True, "dataset_sources": ["crtproduction/name-that-llm-open-pool"],
        "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d)
