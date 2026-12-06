# main.ipynb <- oof.py (the notebook gets fixed Kaggle paths instead of sys.argv)
import json, pathlib
here = pathlib.Path(__file__).parent
src = (here / "oof.py").read_text()
src = src.replace('IN = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"', 'IN = "/kaggle/input"')
src = src.replace('OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"', 'OUT = "/kaggle/working"')
src = src.replace('NEXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 0      # >0: subsample extras (smoke test)', 'NEXTRA = 0')
assert "sys.argv" not in src
md = ("# ntl-tpu-oof — out-of-fold check for the per-prompt assignment (not a submission)\n\n"
      "Own code (yasunorim). Extra training data: the public dataset `dhruvtibarewal/nlm-matched-clean` (used as fit-side rows only, "
      "with a per-fold leak guard). Runs on the TPU VM's CPUs. Source: `name-that-llm/kernels/tpu_oof/oof.py`.")
nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md},
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(here / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote main.ipynb")
