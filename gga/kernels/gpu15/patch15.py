"""Build our GGA GPU notebook v15gpu from the public notebook "GGA Agent 0.429+" by ozertuu (team llmcini), version 22
(Kaggle public notebook, Apache-2.0; saved with a credit cell in base_429.ipynb), plus one part of ours (read fewer
weights at start-up). The JSON is edited as text; nothing is executed here.

Ours (lines marked [ours]):
  F. read fewer weights: the model server loads dfranzen's mirror of albucino's Qwen3.8-Flash-Next-W4A16-FP8PLE
     (the same AutoRound INT4 weights and tokenizer, the PLE table in FP8 instead of BF16: 124.8 GB instead of 181.2 GB,
     56 GB less to read from /kaggle/input). The base's BF16 Intel checkpoint stays attached and is used when the FP8
     one is not mounted. Idea of the swap: zhitaozou's "GGA v5 0.429" notebook (not run there with the server; ours
     adds the start-up measurement and the commit guard below).
  S. start-up (v12gpu's part, read from ../gpu12/patch12.py): the weight precache starts first (8 streams, as the base),
     then the wheels; a monitor logs memory and bytes read every 30 s until the server is healthy.
  G. commit guard: in the commit run (FULL_COMMIT = True in the base), if the model is not ready when serving starts,
     the notebook stops with an error, so no submission is made with a server that did not come up.
Each anchor must occur exactly once in exactly one code cell, else the build fails.
usage: python -I patch15.py base_429.ipynb main.ipynb
"""
import ast, json, os, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
nb = json.load(open(args[0], encoding="utf-8"))

# S. the start-up part of ../gpu12/patch12.py, read as a literal (that file is not run)
_p12 = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu12", "patch12.py"),
                      encoding="utf-8").read())
_lists = {t.id: ast.literal_eval(n.value) for n in _p12.body if isinstance(n, ast.Assign)
          for t in n.targets if isinstance(t, ast.Name) and t.id == "EARLY_REPL"}
_early_new = _lists["EARLY_REPL"][0][1]
_old_n = "        _n = 8 if _mt >= 240 else 3\n"
assert _early_new.count(_old_n) == 1
_early_new = _early_new.replace(_old_n, "        _n = 8   # [ours] v15: as the base; the FP8-PLE weights (125 GB) fit the page cache\n")

REPL = [
    # F. the FP8-PLE checkpoint first, the base's BF16 one as the fallback
    ("FLASH_MODEL_DIR = _find_dir('/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1',\n"
     "                            '*flash-next-w4a16*/**/model.safetensors.index.json')\n",
     "# [ours] v15 F: read fewer weights -- the FP8-PLE checkpoint (124.8 GB; same INT4 weights and tokenizer, PLE table\n"
     "# in FP8) instead of the BF16-PLE one (181.2 GB); the BF16 one is the fallback when the FP8 one is not mounted.\n"
     "FLASH_MODEL_DIR = _find_dir('/kaggle/input/models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/transformers/default/1',\n"
     "                            '*flash-next-w4a16-fp8ple*/**/model.safetensors.index.json')\n"
     "if FLASH_MODEL_DIR is None:   # [ours] v15 F: fallback, the base's checkpoint\n"
     "    FLASH_MODEL_DIR = _find_dir('/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1',\n"
     "                                '*flash-next-w4a16-autoround*/**/model.safetensors.index.json')\n"),
    # S. weights first, then the wheels; start-up monitor
    ("    precache(str(WHEELHOUSE_DIR))   # wheels first (the install reads them), weights stream in meanwhile\n"
     "    FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or \"\"), str(WHEELHOUSE_DIR))\n"
     "    threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),\n"
     "                     kwargs={\"threads\": 8}, daemon=True).start()\n",
     _early_new),
    # G. commit guard
    ("if RERUN or FULL_COMMIT:\n"
     "    MANAGER.wait_until(SERVE_AT_S)\n",
     "if RERUN or FULL_COMMIT:\n"
     "    MANAGER.wait_until(SERVE_AT_S)\n"
     "    if FULL_COMMIT and not RERUN and MANAGER.state != 'ready':   # [ours] v15 G: no submission without a model\n"
     "        show_log_tail()\n"
     "        raise RuntimeError(f'[ours] commit guard: model not ready at {time.time() - NOTEBOOK_START_TIME:.0f}s')\n"),
]
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]
for old, new in REPL:
    hits = [i for i, s in enumerate(src) if old in s]
    assert len(hits) == 1 and src[hits[0]].count(old) == 1, f"patch target not found exactly once: {old[:60]!r} {hits}"
    src[hits[0]] = src[hits[0]].replace(old, new)
for i, s in enumerate(src):
    ast.parse("\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("!", "%"))))
for c, s in zip(cells, src): c["source"] = s
for c in nb["cells"]: c.pop("outputs", None) if c["cell_type"] != "code" else c.update(outputs=[], execution_count=None)
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "Private build by yasunorim (v15gpu). Base: \"GGA Agent 0.429+\" by ozertuu (team llmcini), version 22, "
    "https://www.kaggle.com/code/ozertuu/gga-agent-0-429 , Apache-2.0, with credit (its own credits follow below). "
    "Ours (lines marked [ours]): (F) read fewer weights: the server loads dfranzen's mirror of albucino's "
    "Qwen3.8-Flash-Next-W4A16-FP8PLE (124.8 GB, PLE table in FP8) instead of the BF16-PLE checkpoint (181.2 GB), with "
    "the BF16 one as the fallback (swap idea from zhitaozou's \"GGA v5 0.429\"); (S) the weight precache starts first "
    "and a monitor logs memory and bytes read until the server is up; (G) the commit run stops with an error if the "
    "model is not ready when serving starts."})
json.dump(nb, open(args[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
