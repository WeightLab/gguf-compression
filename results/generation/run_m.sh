#!/bin/bash
# PREDICTIONS M10-M14. As run_gen.sh; prompt_o*.txt from run_i.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen10; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; cp $K k.orig
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3 4 5; do
    go off_r$r "LLAMA_BF16_MMV=0" -m $G "${gen[@]}"
    go rule_r$r "X=1" -m $G "${gen[@]}"
    go slot_off_r$r "LLAMA_GQZ_LIVE=1 LLAMA_BF16_MMV=0" -m $I "${gen[@]}"
    go slot_rule_r$r "LLAMA_GQZ_LIVE=1" -m $I "${gen[@]}"
    go all_r$r "LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1" -m $I "${gen[@]}"
  done
  for i in 0 1 2; do
    go text${i}_off "LLAMA_BF16_MMV=0" -m $G -f prompt_o$i.txt -np 0 -n 128 -c 512
    go text${i}_rule "X=1" -m $G -f prompt_o$i.txt -np 0 -n 128 -c 512
  done
  go ngl14_off "LLAMA_BF16_MMV=0" -m $G -ngl 14 -f C1p.txt -np 32 -n 128 -c 512
  go ngl14_rule "X=1" -m $G -ngl 14 -f C1p.txt -np 32 -n 128 -c 512
  a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
  LLAMA_BF16_MMV=0 $LC/llama-perplexity -m model-bf16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; echo "base exit $?"
  $LC/llama-perplexity -m model-bf16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl.log 2>&1; echo "KLD rule against off, exit $?: $(grep -A1 'KL Divergence' $O/kl.log | tail -1 | cut -c1-110)"
  b=(-f C1p.txt -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99)
  LLAMA_BF16_MMV=0 $LC/llama-perplexity -m model-bf16.gguf "${b[@]}" --load-mode none --kl-divergence-base c1.kld > $O/b512_off.log 2>&1; $LC/llama-perplexity -m model-bf16.gguf "${b[@]}" --load-mode none --kl-divergence-base c2.kld > $O/b512_rule.log 2>&1; echo "batch 512: logits $(cmp -s c1.kld c2.kld && echo identical || echo DIFFERENT)"; rm -f c.kld c1.kld c2.kld
  while IFS='@' read -r name old new; do
    cp k.orig $K
    OLD="$old" NEW="$new" python3 - "$K" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
k = s.index("void mmv_bf16(")
assert s[k:].count(o) == 1, o
open(sys.argv[1], "w").write(s[:k] + s[k:].replace(o, n))
PY
    prc=$?; if [ $prc != 0 ]; then echo "mutant $name: FAIL, not applied"; continue; fi
    touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > b.log 2>&1; rc=$?; [ $rc != 0 ] && { echo "mutant $name: FAIL, build exit $rc"; continue; }
    go mut_$(echo "$name" | tr -c 'a-zA-Z0-9\n' _) "X=1" -m $G -f C1p.txt -np 32 -n 128 -c 512
  done <<'M'
no mutant@float acc2 = 0.f;@float acc2  = 0.f;
sign flipped@fmaf(__uint_as_float(wv.x << 16), xs.x, acc);@fmaf(-__uint_as_float(wv.x << 16), xs.x, acc);
activations at a wrong offset@const float* x = xin + (lb * 64) % in_features;@const float* x = xin + ((lb + 1) * 64) % in_features;
rows off by one@const i64 rr = (i64)tile * rows + tid;@const i64 rr = (i64)tile * rows + tid + 1;
M
  cp k.orig $K; touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > b.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo M_DONE
} 2>&1 | tee $O/run_m.log
