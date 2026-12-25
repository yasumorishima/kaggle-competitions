#!/bin/bash
# Download our private dataset OWNER/santa26-work into DEST.
# 12-25: the whole-dataset download returned 404 for a version that was "ready" while single files downloaded
# fine, so when the whole download does not give CHECK, fetch the files one by one. Many jobs run this at once,
# so each file is retried with a growing wait (429 Too Many Requests), and later passes only fetch what is missing.
# usage: dl_work.sh DEST CHECK   (CHECK = a path inside DEST that must exist afterwards)
D=$1; C=$2; DS="${OWNER:-yasunorim}/santa26-work"
rm -rf "$D"; mkdir -p "$D"
kaggle datasets download "$DS" -p "$D" --unzip >/tmp/dlw.log 2>&1 || true
[ -f "$D/$C" ] && exit 0
echo "whole download failed: $(grep -v '%|' /tmp/dlw.log | tail -1 | cut -c1-160)"
rm -rf "$D"; mkdir -p "$D"
for k in 1 2 3 4 5 6; do
  kaggle datasets files "$DS" --csv --page-size 1000 >/tmp/dlw.files 2>/dev/null && [ "$(wc -l </tmp/dlw.files)" -gt 2 ] && break
  sleep $((k * 20 + RANDOM % 20))
done
tail -n +2 /tmp/dlw.files | cut -d, -f1 > /tmp/dlw.names
for pass in 1 2 3 4; do
  miss=0
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    sub=$(dirname "$f"); b=$(basename "$f"); [ -f "$D/$sub/$b" ] && continue
    mkdir -p "$D/$sub"
    for k in 1 2 3; do
      kaggle datasets download "$DS" -f "$f" -p "$D/$sub" >/dev/null 2>&1 || true
      [ -f "$D/$sub/$b.zip" ] && [ ! -f "$D/$sub/$b" ] && (cd "$D/$sub" && unzip -q -o "$b.zip" && rm -f "$b.zip")
      [ -f "$D/$sub/$b" ] && break
      sleep $((k * 15 + RANDOM % 15))
    done
    [ -f "$D/$sub/$b" ] || miss=$((miss + 1))
  done < /tmp/dlw.names
  echo "file-by-file pass $pass: $(wc -l </tmp/dlw.names) listed, $miss missing"
  [ $miss -eq 0 ] && break
  sleep $((pass * 60))
done
[ -f "$D/$C" ]
