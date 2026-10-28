#!/bin/bash
# zstd on the GGUF header alone, on the tensor data alone, and on the whole file, so the idx8-style estimate
# (which leaves the header raw) can be compared like with like (review 2026-10-28, E1).
# Usage: ./zstd_split.sh models/<file>.gguf <data offset> [levels...]   (offset: "data from byte" in gguf_layout*.txt)
set -euo pipefail
f=$1; off=$2; shift 2; levels=${*:-3 19}
size=$(stat -c %s "$f")
for L in $levels; do
  for part in header data whole; do
    case $part in
      header) cmd=(head -c "$off" "$f"); n=$off ;;
      data) cmd=(tail -c +$((off + 1)) "$f"); n=$((size - off)) ;;
      whole) cmd=(cat "$f"); n=$size ;;
    esac
    t=$(mktemp)
    out=$( { /usr/bin/time -f '%e s %M KB' -o "$t" bash -c '"$@" | zstd -T0 -'"$L"' -c | wc -c' _ "${cmd[@]}"; } )
    echo "$(basename "$f") $part ($n bytes) zstd -$L: $out bytes, $(cat "$t")"
    rm -f "$t"
  done
done
