#!/bin/sh
# Private Kaggle dataset of practice-ground games (kaggle-notes #14), built on the runner at upload time; no game file
# is ever committed to this public repo. Only games whose repo carries an explicit permissive open-source license (MIT, Apache, BSD, CC0) are included
# (user decision 2026-12-10); the source/license list is kept in the private repo (kaggle-private/gga/). The games are
# practice environments only (not decision code). The dataset stays private (isPrivate in dataset-metadata.json).
set -e
D=$(dirname "$0")
T=$(mktemp -d)
for s in 13c-gauntlet bee-b-13 xiii-days-to-save-the-kingdom; do
  curl -sSf -o "$T/$s.zip" "https://play.js13kgames.com/$s.zip"
  mkdir -p "$D/$s" && unzip -qo "$T/$s.zip" -d "$D/$s"
done
ls -d "$D"/*/ | xargs -n1 basename > "$D/PRACTICE_GAMES.txt"
echo "games: $(wc -l < "$D/PRACTICE_GAMES.txt")"
