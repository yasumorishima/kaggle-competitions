# Probe 2 of the Kaggle AI quota (Model Proxy) through Kaggle Benchmarks.
# Internet on, no competition data, no submission. Lists the models, shows how prompts and
# images are passed, and makes a few tiny calls (small max_tokens).
import importlib, inspect, os, subprocess, sys, time, traceback

def sh(c, n=4000):
    print("$", c); r = subprocess.run(c, shell=True, capture_output=True, text=True); print((r.stdout + r.stderr)[-n:])

print("python", sys.version)
print("env keys:", sorted(k for k in os.environ if any(s in k.upper() for s in ("KAGGLE", "MODEL", "PROXY", "BENCH", "LLM"))))
sh("pip list 2>/dev/null | grep -i -E 'bench|kaggle|openai|genai|anthropic'")
kb = None
try:
    kb = importlib.import_module("kaggle_benchmarks")
except Exception as e:
    print("import failed:", e); sh("pip install -q kaggle-benchmarks 2>&1 | tail -3")
    try:
        kb = importlib.import_module("kaggle_benchmarks")
    except Exception:
        traceback.print_exc()
if kb is None:
    print("no kaggle_benchmarks"); sys.exit(0)
root = os.path.dirname(kb.__file__)
print("version", getattr(kb, "__version__", "?"), root)
sh(f"find {root} -name '*.py' | head -80")
sh(f"grep -rn -i -E 'image|max_tokens|temperature|extra_api' {root} --include=*.py | head -80", 9000)
print("dir:", [x for x in dir(kb) if not x.startswith("_")])
llms = getattr(kb, "llms", None)
try:
    keys = sorted(list(llms.keys())) if hasattr(llms, "keys") else sorted(list(llms))
except Exception as e:
    keys = []; print("llms list failed:", e, type(llms), [x for x in dir(llms) if not x.startswith("_")][:40])
print(f"{len(keys)} models:"); [print("  ", k) for k in keys]
print("default llm:", getattr(kb, "llm", None))
if keys:
    m0 = llms[keys[0]]
    print("model type", type(m0), [x for x in dir(m0) if not x.startswith("_")])
    for fn in ("prompt", "respond", "invoke"):
        f = getattr(m0, fn, None)
        if f is not None:
            try:
                print(fn, inspect.signature(f)); print((inspect.getdoc(f) or "")[:1500])
            except Exception as e:
                print(fn, "sig failed", e)
    try:
        print(inspect.getsource(type(m0))[:6000])
    except Exception as e:
        print("source failed", e)

pick = []
for pat in ("flash-lite", "haiku", "mini", "sonnet", "gemini-3", "gemini-4", "gpt-6", "gpt-5"):
    hit = [k for k in keys if pat in k.lower()]
    if hit and hit[0] not in pick:
        pick.append(hit[0])
prompt = "How many times does the letter e appear in the word 'nevertheless'? Answer with the number only."
for k in pick[:6]:
    try:
        m = llms[k]; t = time.time(); out = None
        for call in (lambda: m.prompt(prompt, extra_api_params={"max_tokens": 256}), lambda: m.prompt(prompt)):
            try:
                out = call(); break
            except TypeError as e:
                print("  signature:", e)
        print(f"  {k} ({time.time()-t:.1f}s):", repr(out)[:500])
    except Exception:
        traceback.print_exc()
print("done")
