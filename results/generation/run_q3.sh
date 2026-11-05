#!/bin/bash
# PREDICTIONS Q9, the part against the exact sum, which run_q2.sh skipped: mmvq_exact.py compared with the wrong type number. Adds a kernel mutant that skips the last K block of a row. Libraries from run_q2.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; PY=${PY:?}; LC=$SRC/build-cuda/bin; O=$W/gen16; mkdir -p $O/dump; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/mmvq.cu; cp $K $O/mmvq.cu.orig; A=$W/mmvq_libs2; G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT"
  python3 - "$K" <<'PY'
import sys
s = open(sys.argv[1]).read(); o = "for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {"
assert s.count(o) == 1
open(sys.argv[1], "w").write(s.replace(o, o.replace("kbx < blocks_per_row_x", "kbx < blocks_per_row_x - 1")))
PY
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; rc=$?; echo "build mutant: exit $rc"; mkdir -p $A/mut; cp -a $LC/libggml-cuda.so* $A/mut/; cp $O/mmvq.cu.orig $K
  for f in l1_q8 q15_q8; do for v in nw4 nw1 nw2 nw4rev mut; do env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH LLAMA_MMVQ_DUMP=$O/dump/${f}_$v.bin $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1 > $O/d_${f}_$v.out 2> $O/d_${f}_$v.err; rc=$?; echo "dump $f $v: exit $rc"; done
    $PY mmvq_exact.py $O/dump/${f}_nw4.bin $O/dump/${f}_nw1.bin $O/dump/${f}_nw2.bin $O/dump/${f}_nw4rev.bin $O/dump/${f}_mut.bin; rc=$?; echo "compare $f: exit $rc"; rm -f $O/dump/${f}_*.bin; done
  touch $K; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo Q3_DONE
} 2>&1 | tee $O/run_q3.log
