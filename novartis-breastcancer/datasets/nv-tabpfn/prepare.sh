#!/bin/sh
# Private dataset for component G: TabPFN v2 regressor weights and the pure-python wheels the Kaggle image lacks.
# Built with PriorLabs-TabPFN (Prior Labs License 1.1 = Apache 2.0 + attribution; the licence text goes along).
set -e
cd "$(dirname "$0")"
curl -sSfL --retry 5 -o tabpfn-v2-regressor.ckpt https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt
curl -sSfL --retry 5 -o LICENSE.txt https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/LICENSE.txt
echo "$(cat SHA256)  tabpfn-v2-regressor.ckpt" | sha256sum -c -
pip download -q --no-deps --only-binary=:all: -d . tabpfn==2.2.1 tabpfn-common-utils==0.2.23 posthog==8.20.1 distro eval-type-backport nvidia-ml-py
ls -la
