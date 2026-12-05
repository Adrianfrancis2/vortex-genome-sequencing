#!/bin/bash
# Writes golden_w32.txt and golden_w128.txt (banded references from KSW2 and
# our scalar Gotoh) into the given directory. The full-band golden file ships
# in ref/data/golden.txt.
set -e
DEST=${1:?usage: golden_bands.sh <dir>}
REF=$(cd "$(dirname "$0")/../ref" && pwd)
mkdir -p "$DEST"
make -s -C "$REF"
for w in 32 128; do
  [ -s "$DEST/golden_w$w.txt" ] || "$REF/ksw2_ref" -w "$w" -o "$DEST/golden_w$w.txt" "$REF/data/pairs.txt"
done
