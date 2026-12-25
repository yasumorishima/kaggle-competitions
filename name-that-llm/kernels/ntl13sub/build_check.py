# ntl13 check kernel (own code, kaggle-notes #26): does the T4 inference path (kernels/ntl10/ours_qlr4.py: LoRA merged into
# the torch weights) reproduce the logits that the JAX TPU session yasunorim/ntl13-tpu wrote for the train rows
# (qlr_all18/train_logits.npy, bf16 JAX forward)? The OOF judgement uses those JAX logits; the submission scores the test
# rows with ours_qlr4.py, so the two must agree. CPU kernel (fp32), 48 train rows (seed 0) + the 3 public test rows.
#   python3 build_check.py [tpu]   -> kernels/ntl13sub/check (yasunorim/ntl13-check, CPU) or check_tpu (yasunorim/ntl13-check-tpu:
#   the same torch CPU code on the TPU VM's CPUs, used when the 5 CPU sessions are full)
import sys
TPU = "tpu" in sys.argv[1:]
import json, pathlib
here = pathlib.Path(__file__).parent; lib = (here.parent / "ntl10" / "ours_qlr4.py").read_text()
pre = '''import importlib.util as _iu, subprocess as _sp, sys as _sy
_miss = [m for m in ("transformers", "safetensors", "tokenizers") if _iu.find_spec(m) is None]
if _miss: _sp.run([_sy.executable, "-m", "pip", "install", "-q"] + _miss, check=True)
''' if TPU else ''
main = pre + f'''# ntl13-check (yasunorim): torch merged-LoRA inference vs the JAX train logits of yasunorim/ntl13-tpu
_L = {{"__name__": "ours_qlr4"}}
exec({lib!r}, _L)
qlr4_scores = _L["qlr4_scores"]
import glob, json, os, time, numpy as np, pandas as pd, torch
torch.set_num_threads(os.cpu_count() or 4); t0 = time.time(); OUT = "/kaggle/working/check"; os.makedirs(OUT, exist_ok=True)
tr = pd.read_csv(sorted(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True))[0])
te = pd.read_csv(sorted(glob.glob("/kaggle/input/**/name-that-llm/test.csv", recursive=True))[0])
cls = sorted(tr.model.unique()); res = {{}}
for ad in ("qlr_all18",):
    root = os.path.dirname(sorted(glob.glob(f"/kaggle/input/**/{{ad}}/lora.pt", recursive=True))[0])
    ids = pd.read_csv(f"{{root}}/train_ids.csv").id.astype(str).values; assert (ids == tr.id.astype(str).values).all()
    J = np.load(f"{{root}}/train_logits.npy"); sel = np.sort(np.random.RandomState(0).choice(len(tr), 48, replace=False))
    T = qlr4_scores(list(tr.text.values[sel]) + list(te.text.values), cls, raw=True, devices=["cpu"], max_gpus=0, adapter=ad, log=lambda *a: print(*a, flush=True))
    Tt, Tte = T[:48], T[48:]; Jt = J[sel]; z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    r = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(Tt, Jt)]
    res[ad] = dict(rows=48, r_min=round(min(r), 5), r_mean=round(float(np.mean(r)), 5), argmax_agree=round(float(np.mean(Tt.argmax(1) == Jt.argmax(1))), 4),
                   max_abs_z=round(float(np.abs(z(Tt) - z(Jt)).max()), 4), mean_abs_z=round(float(np.abs(z(Tt) - z(Jt)).mean()), 5),
                   test_rows=len(te), test_finite=bool(np.isfinite(Tte).all()), minutes=round((time.time() - t0) / 60, 1))
    np.save(f"{{OUT}}/{{ad}}_torch48.npy", Tt); np.save(f"{{OUT}}/{{ad}}_sel.npy", sel)
    print(ad, json.dumps(res[ad]), flush=True)
json.dump(res, open(f"{{OUT}}/check.json", "w"), indent=1)
'''
compile(main, "main", "exec"); d = here / ("check_tpu" if TPU else "check"); d.mkdir(exist_ok=True); (d / "main.py").write_text(main)
meta = dict(id="yasunorim/ntl13-check" + ("-tpu" if TPU else ""), title="ntl13-check" + ("-tpu" if TPU else ""), code_file="main.py", language="python", kernel_type="script", is_private=True,
            enable_gpu=False, enable_tpu=TPU, enable_internet=TPU, dataset_sources=[], competition_sources=["name-that-llm"],
            kernel_sources=["yasunorim/ntl13-tpu"], model_sources=["qwen-lm/qwen-3/Transformers/4b-base/1"])
meta.update(machine_shape="TpuV5E8") if TPU else None
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d, len(main))
