# ntl15-tpu (yasunorim, kaggle-notes #26): a second all-rows 4B reader for the stack = kernels/ntl13tpu/main.py (ours) with
# three changes: maxlen 384 instead of 256 (15% of train is over 190 words and was cut), another order of the rows (seed 5),
# and only the all18 run (renamed all18L). Same start (ntl10 adapter), same rows, same JAX trainer.
#   python3 build.py   -> kernels/ntl15tpu/main.py + kernel-metadata.json (yasunorim/ntl15-tpu)
import pathlib, json
here = pathlib.Path(__file__).resolve().parent; src = (here.parent / "ntl13tpu/main.py").read_text()
P = [("MAXLEN, PER, BS, LR, HLR, EPOCHS, HOLD, R, ALPHA = 256,", "MAXLEN, PER, BS, LR, HLR, EPOCHS, HOLD, R, ALPHA = 384,"),
     ("    order = np.concatenate([rs.permutation(len(fit))", "    rs = np.random.RandomState(5); order = np.concatenate([rs.permutation(len(fit))"),
     ('    run("fam", [m for v in fam.values() for m in v], fam, c, fz, BASE, mesh, 3.5 * 3600)', '    pass'),
     ('    run("all18", None, None, c, fz, BASE, mesh, 4.0 * 3600)', '    run("all18L", None, None, c, fz, BASE, mesh, 6.0 * 3600)')]
for a, b in P:
    assert src.count(a) == 1, a; src = src.replace(a, b)
compile(src, "main", "exec"); (here / "main.py").write_text(src)
m = json.loads((here.parent / "ntl13tpu/kernel-metadata.json").read_text()); m.update(id="yasunorim/ntl15-tpu", title="ntl15-tpu")
(here / "kernel-metadata.json").write_text(json.dumps(m, indent=1)); print("wrote", len(src), m["kernel_sources"], m["dataset_sources"])
