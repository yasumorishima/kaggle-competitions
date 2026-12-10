"""Build kernels/dnv/main.ipynb + kernel-metadata.json (yasunorim/casmi26-dnv-tpu, validation only, no submission).

    python3 build.py

Cell 1 holds the worker source as a string (written to /kaggle/working by cell 2); cell 2 is dnv_main.py.
Metadata = e3v-tpu400's (TPU v5e-8 machine, its docker image) with the inputs this check reads.
"""
import ast
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
worker = open(os.path.join(HERE, "dnv_worker.py"), encoding="utf-8").read()
main = open(os.path.join(HERE, "dnv_main.py"), encoding="utf-8").read()
ast.parse(worker)
ast.parse(main)


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source":
     "# casmi26 dnv (yasunorim) - validation only\n\n"
     "Measures the de novo model of [casmi26 522 dn insert](https://www.kaggle.com/code/aideesis/casmi26-522-dn-insert) "
     "(dataset [casmi26 dn model v1](https://www.kaggle.com/datasets/aideesis/casmi26-dn-model-v1) by aideesis) on 400 labelled "
     "held-out molecules (enveda-180 structures not in train.parquet, from aryanawasthiteykik/casmi26-e180-not-in-train, CC BY 4.0). "
     "The checkpoint is read with `torch.load(weights_only=True)` only. CPU decoding on the TPU machine's cores; no submission.\n"},
    code("# ours: the decoding worker (kernels/dnv/dnv_worker.py), written to /kaggle/working by the next cell\nWORKER_SRC = " + repr(worker) + "\n"),
    code(main),
]
for c in cells:
    if c["cell_type"] == "code":
        ast.parse(c["source"])
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), indent=1)
meta = {"id": "yasunorim/casmi26-dnv-tpu", "title": "casmi26 dnv tpu", "code_file": "main.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "true", "enable_gpu": "false", "enable_tpu": "true", "machine_shape": "TpuV5E8",
        "enable_internet": "false",
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
        "dataset_sources": ["aideesis/casmi26-dn-model-v1", "aryanawasthiteykik/casmi26-e180-not-in-train", "metric/rdkit-2026-3-3-wheel"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": ["yasunorim/casmi26-e3v-tpu400"], "model_sources": []}
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
print("wrote main.ipynb", os.path.getsize(os.path.join(HERE, "main.ipynb")), "bytes;", meta["id"])
