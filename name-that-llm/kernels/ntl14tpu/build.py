# ntl14-tpu: shared JAX reader code of kernels/ntl13tpu/main.py (everything before `def run(`, ours) + dom_main.py (ours)
import pathlib, json, sys
here = pathlib.Path(__file__).resolve().parent
src = (here.parent / "ntl13tpu/main.py").read_text(); head = src[:src.index("def run(")]
out = head + (here / "dom_main.py").read_text(); compile(out, "main", "exec"); (here / "main.py").write_text(out)
m = json.loads((here.parent / "ntl13tpu/kernel-metadata.json").read_text())
m.update(id="yasunorim/ntl14-tpu", title="ntl14-tpu", dataset_sources=[], kernel_sources=["yasunorim/ntl13-tpu"])
(here / "kernel-metadata.json").write_text(json.dumps(m, indent=1)); print("wrote", len(out))
