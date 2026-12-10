#!/bin/sh
# Private dataset of the practice-ground games (kaggle-notes #14): the js13kGames 2024 entries listed in
# gga/practice/games.json, fetched at build time on the runner (never committed), one folder per slug, plus the
# marker file the eval kernel looks for. Private on Kaggle (games are third-party jam entries; used only to test
# our agent, not redistributed).
set -e
D=$(dirname "$0")
T=$(mktemp -d)
sh "$D/../../practice/fetch.sh" "$T"
for s in "$T"/ex/*; do cp -r "$s" "$D/"; done
ls "$D" > "$D/PRACTICE_GAMES.txt"
echo "games: $(ls -d "$D"/*/ | wc -l)"
