#!/bin/bash
# PREDICTIONS D1-D7. Run from a directory holding ternary_dot.cpp, tensors.txt and models/ (or tensor files from
# extract). LIBS = ggml's static CPU and base libraries, built from llama.cpp b11727 for this machine; O = results dir.
set -uo pipefail
LIBS=${LIBS:?}; O=${O:?}; COMMIT=${COMMIT:?}; mkdir -p $O; BIN=$O/.bin; mkdir -p $BIN
F="-O3 -march=native -std=c++17"
g++ $F ternary_dot.cpp $LIBS -lpthread -lm -fopenmp -o $BIN/tdot; rc=$?; [ $rc = 0 ] || { echo "build exit $rc"; exit $rc; }
until [ "$(awk '{print ($1 < 0.5)}' /proc/loadavg)" = 1 ]; do sleep 5; done
{ echo "$(date -u +%FT%TZ) commit $COMMIT; $(g++ --version | head -1); flags $F; $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); $(nproc) threads; avx2 $(grep -c -m1 -w avx2 /proc/cpuinfo) bmi2 $(grep -c -m1 -w bmi2 /proc/cpuinfo); load $(cut -d' ' -f1-3 /proc/loadavg)"
  g++ $F -DMUT_SIGN_OFFSET ternary_dot.cpp $LIBS -lpthread -lm -fopenmp -o $BIN/m1; g++ $F -DMUT_MASK_BIT ternary_dot.cpp $LIBS -lpthread -lm -fopenmp -o $BIN/m2
  read m name off rows cols < tensors.txt
  for k in m1 m2; do $BIN/$k tensors/$name.$m.bin 0 $rows $cols check > $O/mutant_$k.txt 2>&1; rc=$?; echo "mutant $k: exit $rc; $(grep -E 'FAIL|all kernels' $O/mutant_$k.txt | tr '\n' ' ')"; done
  while read m name off rows cols; do
    tag=$m.$name
    $BIN/tdot tensors/$name.$m.bin 0 $rows $cols time 7 1 4 > $O/$tag.tsv 2>&1; rc=$?; echo "$tag: exit $rc; $(grep -m1 '^# [0-9]' $O/$tag.tsv | cut -c3-200)"
  done < tensors.txt
  echo DOTDONE
} 2>&1 | tee $O/run_dot.log
rm -rf $BIN
