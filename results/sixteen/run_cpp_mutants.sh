#!/bin/bash
# PREDICTION F7: mutants of the C++ reassembly of F16 and BF16, each built and run on a synthetic container with both types; the source is restored and rebuilt at the end.
# SRC = the gqz llama.cpp tree, CMAKE = cmake, PY = python with numpy, W = a scratch directory. Run from the repo root.
set -u
SRC=${SRC:?}; CMAKE=${CMAKE:?}; PY=${PY:?}; W=${W:?}; O=results/sixteen; mkdir -p $W
F=$SRC/src/llama-gqz.cpp; cp $F $W/gqz.orig
$PY -c "
import pathlib, numpy as np, test_gguf_pack as t, gguf_pack as gp
s = pathlib.Path('$W/t.gguf'); t.tiny_gguf(s, np.random.default_rng(1)); gp.pack(str(s), '$W/t.gqz', 256, None)" > /dev/null
{ echo "$(date -u +%FT%TZ) llama.cpp $(git -C $SRC rev-parse --short HEAD) + working tree"
  run() { $CMAKE --build $SRC/build --target llama-gqz-unpack -j4 > $W/b.log 2>&1; rc=$?; echo -n "build exit $rc, "; rm -f $W/o.gguf; $SRC/build/bin/llama-gqz-unpack $W/t.gqz $W/o.gguf 2 > $W/u.log 2>&1; rc=$?; echo -n "unpack exit $rc, "; cmp -s $W/t.gguf $W/o.gguf && echo -n "bytes identical" || echo -n "bytes DIFFERENT"; }
  echo "no mutant: $(run)"
  while IFS='@' read -r name old new; do
    cp $W/gqz.orig $F
    OLD="$old" NEW="$new" $PY - "$F" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
assert s.count(o) == 1, o
open(sys.argv[1], "w").write(s.replace(o, n))
PY
    [ $? = 0 ] || { echo "$name: FAIL, mutation not applied"; continue; }
    r=$(run); case "$r" in *DIFFERENT*) v=CAUGHT;; *) v=SURVIVED;; esac
    echo "$name: $v ($r)"
  done <<'M'
F16 low mantissa bits lost@(b & 0x7F) << 3 | (a & 7))@(b & 0x7F) << 3)
F16 sign lost@(uint16_t) ((b >> 7) << 15 | (a >> 3) << 10@(uint16_t) ((a >> 3) << 10
BF16 exponent shifted@(uint16_t) ((b >> 7) << 15 | a << 7 | (b & 0x7F))@(uint16_t) ((b >> 7) << 15 | a << 6 | (b & 0x7F))
8-bit raw path off by one@out[i - i0] = v.raw[i];@out[i - i0] = v.raw[i ? i - 1 : 0];
alphabet of m read as 64@uint64_t A = f.alphabet;@uint64_t A = f.name[0] == 'm' ? 64 : f.alphabet;
M
  cp $W/gqz.orig $F; echo "restored: $(run)"; git -C $SRC diff --quiet HEAD -- src/llama-gqz.cpp; cmp $F $W/gqz.orig && echo "source restored"
  echo MUTDONE
} 2>&1 | tee $O/run_cpp_mutants.log
