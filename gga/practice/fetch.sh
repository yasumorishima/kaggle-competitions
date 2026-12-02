#!/bin/sh
# Fetch and unpack the practice games (gga/practice/games.json slugs, js13kGames 2024) into DEST (the scratchpad;
# never the repo). Each zip is unpacked into its own new directory; nothing in it is executed here.
#   sh fetch.sh DEST
set -e
DEST="$1"; test -n "$DEST" || { echo "usage: fetch.sh DEST"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DEST/zips" "$DEST/ex"
for s in $(python3 -I -c "import json,sys; print(' '.join(g['slug'] for g in json.load(open(sys.argv[1]))['games'].values()))" "$HERE/games.json"); do
  test -s "$DEST/zips/$s.zip" || curl -sSf -o "$DEST/zips/$s.zip" "https://play.js13kgames.com/$s.zip"
  test -d "$DEST/ex/$s" || { mkdir -p "$DEST/ex/$s" && unzip -qo "$DEST/zips/$s.zip" -d "$DEST/ex/$s"; }
done
echo "fetched into $DEST/ex"
