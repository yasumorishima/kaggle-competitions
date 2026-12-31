#!/bin/sh
# Private dataset yasunorim/nv-tabicl for component H: TabICL v2 regressor weights (jingang/TabICL, BSD 3-Clause) and the
# tabicl 2.2.1 wheel (Soda team, Inria, BSD 3-Clause); the licence text goes along. Created 12-31 through
# POST www.kaggle.com/api/v1/blobs/upload + datasets/create/new (private). The weights are not kept in git.
set -e
cd "$(dirname "$0")"; mkdir -p out && cd out
curl -sSfL --retry 5 -o tabicl-regressor-v2-20260212.ckpt https://huggingface.co/jingang/TabICL/resolve/main/tabicl-regressor-v2-20260212.ckpt
echo "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a  tabicl-regressor-v2-20260212.ckpt" | sha256sum -c -
curl -sSfL -o README_hf.md https://huggingface.co/jingang/TabICL/resolve/main/README.md
pip download -q --no-deps -d . tabicl==2.2.1
unzip -p tabicl-2.2.1-py3-none-any.whl 'tabicl-2.2.1.dist-info/licenses/LICENSE' > LICENSE
ls -la
