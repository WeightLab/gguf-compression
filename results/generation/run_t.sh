#!/bin/bash
# PREDICTIONS T1-T7. As run_gen.sh; adds model-f16-idx8.gguf, model-f16n.gguf and model-f16n-idx8.gguf from scripts/idx8_gguf.py and scripts/f16_low3.py of mixed-precision-quantization.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen13; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; cp $K k.orig
B="model-bf16.gguf --no-mmap"; F="model-f16.gguf --no-mmap"; N="model-f16n.gguf --no-mmap"; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
check() { local l=$1 e=$2 m=$3; env $L LLAMA_IDX8_CHECK=1 $e $P -m $m -f C1p.txt -np 8 -n 1 > $O/$l.out 2> $O/$l.err; local rc=$?
  echo "$l: exit $rc, $(grep -c IDX8_CHECK $O/$l.err) tensors, $(grep IDX8_CHECK $O/$l.err | awk '{for(i=1;i<=NF;i++){if($i~/^wrong,?$/)w+=$(i-1); if($i~/^zero$/)z+=$(i-1); if($i~/^flushed;?$/)f+=$(i-1); if($i~/^weights,?$/)n+=$(i-1)}}END{print n+0, "weights,", w+0, "wrong,", z+0, "zero signs,", f+0, "flushed"}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  ls -l model-idx8.gguf model-f16-idx8.gguf model-f16n-idx8.gguf model-f16n.gguf | awk '{print $5, $NF}'
  for pair in "model-f16-idx8.gguf model-f16.gguf" "model-f16n-idx8.gguf model-f16n.gguf"; do set -- $pair; $LC/llama-idx8-check $1 $2 4 > $O/idx8check_$1.txt 2>&1; rc=$?; echo "idx8-check $1: exit $rc, $(tail -1 $O/idx8check_$1.txt | cut -c1-160)"; done
  check check_f16 "X=1" model-f16-idx8.gguf; check check_f16n "X=1" model-f16n-idx8.gguf
  for m in model-f16-idx8.gguf model-f16n-idx8.gguf; do LLAMA_GQZ_LIVE=1 LLAMA_GQZ_GPU_CHECK=1 $P -m $m -f C1p.txt -np 8 -n 1 > $O/gpucheck_$m.out 2> $O/gpucheck_$m.err; rc=$?; echo "GPU decode against CPU decode, $m: exit $rc, $(grep -E 'checked' $O/gpucheck_$m.err | tail -1 | cut -c1-120)"; done
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3 4 5; do
    go bf16_mmv_r$r "X=1" -m $B "${gen[@]}"
    go bf16_all_r$r "$L" -m model-idx8.gguf "${gen[@]}"
    go bf16_slot_r$r "LLAMA_GQZ_LIVE=1" -m model-idx8.gguf "${gen[@]}"
    go f16_off_r$r "LLAMA_BF16_MMV=0" -m $F "${gen[@]}"
    go f16_mmv_r$r "X=1" -m $F "${gen[@]}"
    go f16_all_r$r "$L" -m model-f16-idx8.gguf "${gen[@]}"
    go f16_slot_r$r "LLAMA_GQZ_LIVE=1" -m model-f16-idx8.gguf "${gen[@]}"
    go f16n_mmv_r$r "X=1" -m $N "${gen[@]}"
    go f16n_all_r$r "$L" -m model-f16n-idx8.gguf "${gen[@]}"
  done
  a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
  LLAMA_BF16_MMV=0 $LC/llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; echo "base exit $?"
  $LC/llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_mmv.log 2>&1; echo "KLD mmv_f16 against llama.cpp, exit $?: $(grep -A1 'KL Divergence' $O/kl_mmv.log | tail -1 | cut -c1-110)"
  env $L $LC/llama-perplexity -m model-f16-idx8.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_all.log 2>&1; echo "KLD all coded against llama.cpp, exit $?: $(grep -A1 'KL Divergence' $O/kl_all.log | tail -1 | cut -c1-110)"; rm -f c.kld
  while IFS='@' read -r name old new; do
    cp k.orig $K
    OLD="$old" NEW="$new" python3 - "$K" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
k = s.index("static __device__ __forceinline__ float f16_lo(")
assert s[k:].count(o) == 1, o
open(sys.argv[1], "w").write(s[:k] + s[k:].replace(o, n))
PY
    prc=$?; if [ $prc != 0 ]; then echo "mutant $name: FAIL, not applied"; continue; fi
    touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > b.log 2>&1; rc=$?; [ $rc != 0 ] && { echo "mutant $name: FAIL, build exit $rc"; continue; }
    check mut_$(echo "$name" | tr -c 'a-zA-Z0-9\n' _) "X=1" model-f16n-idx8.gguf
  done <<'M'
low bits dropped@((w >> 7) & 0x00070007u)@(0u)
a mantissa bit misplaced@((w & 0x007F007Fu) << 3)@((w & 0x007F007Fu) << 2)
sign lost@(sm4 & 0x80808080u)@(0u)
M
  cp k.orig $K; touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-idx8-check -j4 > b.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo T_DONE
} 2>&1 | tee $O/run_t.log
