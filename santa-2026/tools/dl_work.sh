#!/bin/bash
# Download our private dataset OWNER/santa26-work into DEST.
# 12-25: the whole-dataset download returned 404 for a version that was "ready" while single files downloaded
# fine, so when the whole download does not give CHECK, fall back to fetching the files one by one.
# usage: dl_work.sh DEST CHECK   (CHECK = a path inside DEST that must exist afterwards)
D=$1; C=$2; DS="${OWNER:-yasunorim}/santa26-work"
for t in 1 2 3; do
  rm -rf "$D"; mkdir -p "$D"
  kaggle datasets download "$DS" -p "$D" --unzip >/tmp/dlw.log 2>&1 || true
  [ -f "$D/$C" ] && exit 0
  echo "whole download try $t failed: $(grep -v '%|' /tmp/dlw.log | tail -1 | cut -c1-160)"
  rm -rf "$D"; mkdir -p "$D"
  kaggle datasets files "$DS" --csv --page-size 1000 2>/dev/null | tail -n +2 | cut -d, -f1 > /tmp/dlw.files || true
  n=0; while IFS= read -r f; do
    [ -n "$f" ] || continue
    sub=$(dirname "$f"); mkdir -p "$D/$sub"
    kaggle datasets download "$DS" -f "$f" -p "$D/$sub" >/dev/null 2>&1 || true
    b=$(basename "$f"); [ -f "$D/$sub/$b.zip" ] && [ ! -f "$D/$sub/$b" ] && (cd "$D/$sub" && unzip -q -o "$b.zip" && rm -f "$b.zip")
    n=$((n + 1))
  done < /tmp/dlw.files
  echo "file-by-file: $n files listed, $(find "$D" -type f | wc -l) on disk"
  [ -f "$D/$C" ] && exit 0
  sleep $((t * 60))
done
exit 1
