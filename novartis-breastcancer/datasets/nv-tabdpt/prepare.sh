#!/bin/sh
# Private dataset yasunorim/nv-tabdpt for component DPT: TabDPT v1.3 weights (Layer 6, Apache 2.0, arXiv 2410.18164) and
# the tabdpt 1.3.2 package (Apache 2.0) flattened to tabdpt__<file>.py, with two patches so it needs no extra wheel on
# Kaggle: omegaconf.OmegaConf.create -> a small attribute-dict class, and `import faiss` made optional (faiss is only used
# for context_reduction='retrieval', which we do not use). The licence text goes along. Created 12-26 through
# POST www.kaggle.com/api/v1/blobs/upload + datasets/create/new (private).
set -e
cd "$(dirname "$0")"; mkdir -p out && cd out
curl -sSfL --retry 5 -o tabdpt1_3.safetensors https://huggingface.co/Layer6/TabDPT/resolve/main/tabdpt1_3.safetensors
curl -sSfL --retry 5 -o LICENSE https://huggingface.co/Layer6/TabDPT/resolve/main/LICENSE
echo "$(cat ../SHA256)  tabdpt1_3.safetensors" | sha256sum -c -
pip download -q --no-deps -d . tabdpt==1.3.2 && rm -rf pk && mkdir pk && cd pk && unzip -q ../tabdpt-1.3.2-py3-none-any.whl && cd tabdpt
python3 - <<'PY'
s = open('estimator.py').read()
s = s.replace("from omegaconf import OmegaConf\n", '''class _NS(dict):
    # (patch) tiny stand-in for omegaconf.OmegaConf.create: attribute access over nested dicts
    def __getattr__(self, k):
        v = self[k]
        return _NS(v) if isinstance(v, dict) and not isinstance(v, _NS) else v
    def __setattr__(self, k, v):
        self[k] = v
class OmegaConf:
    @staticmethod
    def create(d):
        def conv(x):
            return _NS({k: conv(v) for k, v in x.items()}) if isinstance(x, dict) else x
        return conv(d)
''')
s = s.replace("from huggingface_hub import hf_hub_download\n", "try:\n    from huggingface_hub import hf_hub_download\nexcept ImportError:\n    hf_hub_download = None\n")
open('estimator.py', 'w').write(s)
u = open('utils.py').read()
u = u.replace("import faiss\n", "try:\n    import faiss  # (patch) only needed for context_reduction='retrieval'\nexcept ImportError:\n    faiss = None\n")
open('utils.py', 'w').write(u)
PY
for f in *.py; do cp "$f" "../../tabdpt__$f"; done
cd ../.. && rm -rf pk tabdpt-1.3.2-py3-none-any.whl && ls -la
