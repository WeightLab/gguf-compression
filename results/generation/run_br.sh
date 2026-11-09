#!/bin/bash
# PREDICTIONS BR1-BR3. LLAMA_Q8_REUSE=1 (q8_1 activations reused across products in one evaluation) on quantized files.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[a-q]2?.sh|run_bm[78]?.sh|llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen72; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; K=$SRC/ggml/src/ggml-cuda/mmvq.cu; A=$W/mm_libs; GM=$HOME/compression/gguf-models/models
declare -A F=([q15_q4km]=$GM/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_q8]=$GM/Qwen2.5-1.5B-Instruct-Q8_0.gguf [gr_q4km]=$W/granite-Q4_K_M.gguf [gr_q8]=$W/granite-Q8_0.gguf [q06_q5km]=$W/model-Q5_K_M.gguf)
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  (cd $(dirname ${F[q15_q4km]}) && sha256sum $(basename ${F[q15_q4km]}) $(basename ${F[q15_q8]})) > $O/sha256.txt; (sha256sum granite-Q4_K_M.gguf granite-Q8_0.gguf model-Q5_K_M.gguf) >> $O/sha256.txt
  # mutant first: any copy of this evaluation is reused, whatever its key
  cp $K $O/mmvq.orig; sed -i 's/e.base == base \&\& e.data == src1->data \&\&/true \&\&/' $K; echo "mutant lines: $(grep -c 'q8_reuse_epoch \&\& true \&\&' $K)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_mut.log 2>&1; echo "build mutant exit $?"; mkdir -p $A/q8_mut; cp -a $LC/libggml-cuda.so* $A/q8_mut/
  cp $O/mmvq.orig $K; touch $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  for k in q15_q4km q15_q8 gr_q4km gr_q8 q06_q5km; do
    env LLAMA_Q8_REUSE=1 LD_LIBRARY_PATH=$A/q8_mut:$LD_LIBRARY_PATH $P -m ${F[$k]} --no-mmap -f C1p.txt -np 32 -n 16 -c 512 -r 1 > $O/mut_$k.out 2> $O/mut_$k.err; echo "mutant $k: exit $?, $(grep -m1 '^tokens' $O/mut_$k.out | sha256sum | cut -c1-12)"
  done
  for r in 1 2; do for k in q15_q4km q15_q8 gr_q4km gr_q8 q06_q5km; do tok ${k}_off_r$r "" ${F[$k]}; tok ${k}_on_r$r "LLAMA_Q8_REUSE=1" ${F[$k]}; done; done
  for k in q15_q4km q15_q8 gr_q4km gr_q8 q06_q5km; do $P -m ${F[$k]} --no-mmap -f C1p.txt -np 32 -n 16 -c 512 -r 1 > $O/off16_$k.out 2>/dev/null; echo "off 16 tokens $k: $(grep -m1 '^tokens' $O/off16_$k.out | sha256sum | cut -c1-12)"; done
  echo BR_DONE
} 2>&1 | tee -a $O/run_br.log
