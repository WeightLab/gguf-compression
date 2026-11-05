#!/bin/bash
# PREDICTIONS R1-R5. As run_gen.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen11; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; cp $K k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
check() { local l=$1 e=$2; env $L LLAMA_IDX8_CHECK=1 $e $P -m $I -f C1p.txt -np 8 -n 1 > $O/$l.out 2> $O/$l.err; local rc=$?
  echo "$l: exit $rc, $(grep -c IDX8_CHECK $O/$l.err) tensors, $(grep IDX8_CHECK $O/$l.err | awk '{for(i=1;i<=NF;i++){if($i~/^wrong,?$/)w+=$(i-1); if($i~/^zero$/)z+=$(i-1); if($i~/^flushed;?$/)f+=$(i-1); if($i~/^weights,?$/)n+=$(i-1)}}END{print n+0, "weights,", w+0, "wrong,", z+0, "zero signs,", f+0, "flushed"}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  check check_v5 "LLAMA_IDX8_VARIANT=5"; check check_v3 "LLAMA_IDX8_VARIANT=3"; check check_g16 "LLAMA_IDX8_VARIANT=16"; check check_g32 "LLAMA_IDX8_VARIANT=32 LLAMA_IDX8_BLOCKS=18"
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3 4 5; do
    go gguf_r$r "X=1" -m $G "${gen[@]}"
    go v3_r$r "$L" -m $I "${gen[@]}"
    go g16_r$r "$L LLAMA_IDX8_VARIANT=16" -m $I "${gen[@]}"
    go g32_b18_r$r "$L LLAMA_IDX8_VARIANT=32 LLAMA_IDX8_BLOCKS=18" -m $I "${gen[@]}"
    go v5_r$r "$L LLAMA_IDX8_VARIANT=5" -m $I "${gen[@]}"
    go v5_T512_b18_r$r "$L LLAMA_IDX8_VARIANT=5 LLAMA_IDX8_T=512 LLAMA_IDX8_BLOCKS=18" -m $I "${gen[@]}"
  done
  while IFS='@' read -r name old new; do
    cp k.orig $K
    OLD="$old" NEW="$new" python3 - "$K" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
k = s.index("void fused_mmvf_idx8_v5(")
e = s.index("void mmv_bf16(")
assert s[k:e].count(o) == 1, o
open(sys.argv[1], "w").write(s[:k] + s[k:e].replace(o, n) + s[e:])
PY
    prc=$?; if [ $prc != 0 ]; then echo "mutant $name: FAIL, not applied"; continue; fi
    touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > b.log 2>&1; rc=$?; [ $rc != 0 ] && { echo "mutant $name: FAIL, build exit $rc"; continue; }
    check mut_$(echo "$name" | tr -c 'a-zA-Z0-9\n' _) "LLAMA_IDX8_VARIANT=5"
  done <<'M'
exponent 0 not marked@if (v == 0) pm |= 1u << have;@if (v == 0) pm |= 0u << have;
base off by one@const u32 base4 = (u32)base * 0x01010101u;@const u32 base4 = (u32)(base + 1) * 0x01010101u;
count of the entry wrong@const int kk = (int)(m >> 29);@const int kk = (int)(m >> 29) ? (int)(m >> 29) - 0 + (m >> 31 & 1) : 0;
M
  cp k.orig $K; touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > b.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo R_DONE
} 2>&1 | tee $O/run_r.log
