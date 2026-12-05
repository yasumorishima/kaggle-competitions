"""Build our GGA GPU notebook v12gpu from the public notebook "GGA 0.388 | Stateful Thinking Coach + Fast Actor" by
Pratham Jain (kindasomethin), version 2, Apache-2.0 (saved with a credit cell in base_388.ipynb), plus ONE part of ours.
The JSON is edited as text; nothing is executed here.

Ours (the start-up part of v11gpu, ported unchanged; the base has the same slow weight-loading path as ozertuu v10:
wheel precache, then the 26-28 s SGLang tar extraction, and only then a 3-stream weight precache):
  1. the weight precache thread starts first (about 45 s sooner); 8 read streams when MemTotal >= 240 GB, else 3;
  2. a start-up monitor prints memory and bytes read every 30 s until the server is healthy.
  --measure (default in build.sh): FULL_COMMIT = True, so the commit run also starts the model server (as ozertuu v10
  did) and its log shows the start-up seconds; the base starts the server only in the competition rerun. No agent
  change. Without --measure the commit run skips the server and the part is only active in the rerun.
usage: python -I patch12.py [--measure] base_388.ipynb main.ipynb
"""
import json, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
MEASURE = "--measure" in sys.argv[1:]
nb = json.load(open(args[0], encoding="utf-8"))
# 1. start-up (from ../gpu/patch.py, flag --early of v11gpu), unchanged
EARLY_REPL = [
    # 5. start-up: weight precache first, and a start-up monitor (no agent change)
    ("    precache(str(WHEELHOUSE_DIR))   # wheels first (the install reads them), weights stream in meanwhile\n"
     "    FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or \"\"), str(WHEELHOUSE_DIR))\n"
     "    threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),\n"
     "                     kwargs={\"threads\": 3}, daemon=True).start()\n",
     "    # [ours] --early: the weights stream in from the start (they set the server's ready time), then the wheels\n"
     "    def _ours_pc_threads():   # [ours] more read streams only when the page cache can hold all 185 GB of weights\n"
     "        try:\n"
     "            _mt = [int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemTotal:')][0] / 1e6\n"
     "        except Exception:\n"
     "            _mt = 0.0\n"
     "        _n = 8 if _mt >= 240 else 3\n"
     "        print(f'[startup] MemTotal {_mt:.0f} GB -> weight precache threads {_n}', flush=True)\n"
     "        return _n\n"
     "    threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),\n"
     "                     kwargs={\"threads\": _ours_pc_threads()}, daemon=True).start()\n"
     "    def _startup_monitor():   # [ours] memory and bytes read every 30 s until the server is healthy (15 min at most)\n"
     "        def _io(pid):\n"
     "            try:\n"
     "                return dict(l.split(': ') for l in open(f'/proc/{pid}/io').read().split('\\n') if ': ' in l)\n"
     "            except Exception:\n"
     "                return {}\n"
     "        while time.time() - NOTEBOOK_START_TIME < 900:\n"
     "            try:\n"
     "                mem = {l.split(':')[0]: int(l.split()[1]) / 1e6 for l in open('/proc/meminfo') if l.split()[1:2]}\n"
     "                me = _io('self')\n"
     "                sg = {}   # SGLang and its workers: the processes of its session (start_new_session=True)\n"
     "                for d in os.listdir('/proc') if FLASH_PROC is not None else ():\n"
     "                    try:\n"
     "                        if d.isdigit() and int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[3]) == FLASH_PROC.pid:\n"
     "                            for k, v in _io(d).items():\n"
     "                                sg[k] = int(sg.get(k, 0)) + int(v)\n"
     "                    except Exception:\n"
     "                        pass\n"
     "                print(f\"[startup] {time.time() - NOTEBOOK_START_TIME:.0f}s mem total {mem.get('MemTotal', 0):.0f} GB, \"\n"
     "                      f\"available {mem.get('MemAvailable', 0):.0f}, cached {mem.get('Cached', 0):.0f}; read: notebook \"\n"
     "                      f\"{int(me.get('rchar', 0)) / 1e9:.1f} GB, sglang {int(sg.get('rchar', 0)) / 1e9:.1f} GB \"\n"
     "                      f\"(disk {int(sg.get('read_bytes', 0)) / 1e9:.1f})\", flush=True)\n"
     "                if FLASH_PROC is not None and _flash_healthy():\n"
     "                    return\n"
     "            except Exception as e:\n"
     "                print('[startup] monitor', repr(e), flush=True)\n"
     "            time.sleep(30)\n"
     "    threading.Thread(target=_startup_monitor, daemon=True).start()\n"
     "    precache(str(WHEELHOUSE_DIR))   # wheels (the install reads them)\n"
     "    FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or \"\"), str(WHEELHOUSE_DIR))\n"),
]
MEASURE_REPL = [
    ("FULL_COMMIT = False   # True: start the model server in the commit run too (a full smoke test)\n",
     "FULL_COMMIT = True   # [ours] v12: start the server in the commit run too, so its log shows the start-up seconds\n"),
]
REPL = EARLY_REPL + (MEASURE_REPL if MEASURE else [])
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]
for old, new in REPL:
    hits = [i for i, s in enumerate(src) if old in s]
    assert len(hits) == 1 and src[hits[0]].count(old) == 1, f"patch target not found exactly once: {old[:60]!r} {hits}"
    src[hits[0]] = src[hits[0]].replace(old, new)
for c, s in zip(cells, src): c["source"] = s
for c in nb["cells"]: c.pop("outputs", None) if c["cell_type"] != "code" else c.update(outputs=[], execution_count=None)
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "Private build by yasunorim (v12gpu). Base: \"GGA 0.388 | Stateful Thinking Coach + Fast Actor\" by Pratham Jain "
    "(kindasomethin), version 2, https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor , "
    "Apache-2.0, with credit (its own credits follow below). "
    "Our change (lines marked [ours]), start-up only, no agent change: the weight precache starts first, with 8 read "
    "streams when the machine has 240 GB of RAM or more, and a monitor logs memory and bytes read until the server is up"
    + ("; the commit run also starts the model server so that its log shows the start-up time" if MEASURE else "")
    + "."})
json.dump(nb, open(args[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
