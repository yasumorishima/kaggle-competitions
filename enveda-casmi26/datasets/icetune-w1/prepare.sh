#!/bin/sh
# ours (11-29): the fine-tuned ICEBERG intensity weights from our kernel yasunorim/casmi26-icetune (version 1 = icetune-1:
# inten.pt of ahmedberatozer/casmi26-iceberg, further trained 2 epochs on 24,000 enveda-180 timsTOF spectra, lr 3e-5).
# Run before icetune-2 is pushed so the latest output is still version 1.
set -e
D=$(dirname "$0")
kaggle kernels output yasunorim/casmi26-icetune -p "$D" --file-pattern 'inten_ft.pt|report.json' || kaggle kernels output yasunorim/casmi26-icetune -p "$D"
rm -f "$D"/*.log
ls -la "$D"
test -s "$D/inten_ft.pt"
