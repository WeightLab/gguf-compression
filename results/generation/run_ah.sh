#!/bin/bash
# PREDICTIONS AH1-AH2.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen33; mkdir -p $O/dump; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  d() { rm -f $O/dump/$1*; env LLAMA_GQZ_LAYERS=$O/dump/$1 "${@:2}" $P -m model-bf16.gguf --no-mmap -f C1p.txt -np 512 -n 2 -c 1024 -r 1 > $O/$1.out 2> $O/$1.err; local rc=$?; echo "$1: exit $rc, $(ls -l $O/dump/$1 2>/dev/null | awk '{print $5}') bytes"; }
  d off LLAMA_GQZ_INPUT_ASYNC=0; d on X=1; d pert LLAMA_GQZ_PERTURB=1e-7; cmp $O/dump/off $O/dump/on; rc=$?; echo "512 tokens, waits vs queued: cmp exit $rc"; cmp $O/dump/off $O/dump/pert > /dev/null; rc=$?; echo "waits vs perturbed: cmp exit $rc"; rm -f $O/dump/*
  a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99); LLAMA_BF16_MMV=0 LLAMA_GQZ_INPUT_ASYNC=0 $LC/llama-perplexity -m model-bf16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; rc=$?; echo "base exit $rc"; LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $LC/llama-perplexity -m model-idx8.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_all.log 2>&1; rc=$?; echo "KLD exit $rc: $(grep -A1 'KL Divergence' $O/kl_all.log | tail -1 | cut -c1-110)"; rm -f c.kld
  for f in l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km; do for v in 0 1; do env LLAMA_GQZ_INPUT_ASYNC=$v $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 1 > $O/q_${f}_$v.out 2> $O/q_${f}_$v.err; rc=$?; echo "$f async $v: exit $rc, tokens $(grep -m1 '^tokens' $O/q_${f}_$v.out | sha256sum | cut -c1-12)"; done; done
  LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_PHASE=1 $P -m model-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/phase.out 2> $O/phase.err; rc=$?; echo "phase exit $rc"; grep IDX8_PHASE $O/phase.err > $O/phase.log; wc -l < $O/phase.log; grep 'round 2' $O/phase.log | cut -c1-160
  echo AH_DONE
} 2>&1 | tee -a $O/run_ah.log
