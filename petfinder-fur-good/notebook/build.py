# analysis.py ("# %%" cells) -> analysis.ipynb
import json, pathlib, re
h = pathlib.Path(__file__).parent; cells = []
for b in re.split(r"^# %%", (h / "analysis.py").read_text(), flags=re.M)[1:]:
    head, _, body = b.partition("\n"); body = body.strip("\n")
    if "[md]" in head: cells.append(dict(cell_type="markdown", metadata={}, source=re.sub(r"^# ?", "", body, flags=re.M)))
    else: compile(body, "cell", "exec"); cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=body))
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=4), open(h / "analysis.ipynb", "w"), indent=1)
print(len(cells), "cells")
