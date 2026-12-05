# Probe of the Kaggle AI quota (Model Proxy) through Kaggle Benchmarks.
# CPU, internet on, no submission. Calls one cheap model a few times with a small max_tokens.
import glob, importlib, json, os, subprocess, sys, time, traceback

def sh(c):
    print("$", c); print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-3000:])

print("python", sys.version)
print("env keys with KAGGLE/MODEL/PROXY/BENCH:",
      sorted(k for k in os.environ if any(s in k.upper() for s in ("KAGGLE", "MODEL", "PROXY", "BENCH", "LLM"))))
sh("pip list 2>/dev/null | grep -i -E 'bench|kaggle|openai|genai|anthropic'")

kb = None
for name in ("kaggle_benchmarks", "kbench"):
    try:
        kb = importlib.import_module(name); print("imported", name, getattr(kb, "__version__", "")); break
    except Exception as e:
        print("import", name, "failed:", e)
if kb is None:
    sh("pip install -q kaggle-benchmarks 2>&1 | tail -3")
    try:
        kb = importlib.import_module("kaggle_benchmarks"); print("imported after install")
    except Exception as e:
        print("still failed:", e)

labels = []
try:
    import pandas as pd
    for f in glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("/kaggle/input/**/*.parquet", recursive=True):
        df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f, nrows=200000)
        print(f, df.shape, list(df.columns)[:12])
        for c in df.columns:
            if c.lower() in ("model", "label", "target", "llm", "model_name"):
                labels = sorted(df[c].astype(str).unique()); print("labels in", c, ":", labels)
except Exception:
    traceback.print_exc()

if kb is not None:
    print("dir(kbench):", [x for x in dir(kb) if not x.startswith("_")])
    llms = getattr(kb, "llms", None)
    keys = []
    try:
        keys = sorted(list(llms.keys())) if hasattr(llms, "keys") else sorted(list(llms))
    except Exception as e:
        print("llms list failed:", e, type(llms), [x for x in dir(llms) if not x.startswith("_")][:40])
    print(f"{len(keys)} models:"); [print("  ", k) for k in keys]
    if labels:
        print("labels vs proxy models:")
        for l in labels:
            hit = [k for k in keys if l.lower().replace("-", "").replace(".", "") in k.lower().replace("-", "").replace(".", "")]
            print("  ", l, "->", hit)
    cheap = [k for k in keys if any(s in k for s in ("flash-lite", "luna", "haiku", "flash", "mini", "gpt-oss-20b"))] or keys[:1]
    prompt = "Write two sentences about rain."
    for k in cheap[:2]:
        try:
            m = llms[k]
            print("model obj", k, [x for x in dir(m) if not x.startswith("_")][:40])
            t = time.time()
            out = None
            for call in (lambda: m.prompt(prompt, extra_api_params={"max_tokens": 128}),
                         lambda: m.prompt(prompt),
                         lambda: m(prompt)):
                try:
                    out = call(); break
                except TypeError as e:
                    print("  signature:", e)
            print(f"  {k} ({time.time()-t:.1f}s):", repr(out)[:800])
        except Exception:
            traceback.print_exc()
print("done")
