#!/bin/bash
# PREDICTIONS KA (section 85). KV cache types in llama.cpp (stock build, 8f97d82da): quality as KLD against the default
# f16 cache, speed by context depth, and memory, on one model. Configurations (name:K type:V type:environment):
# the default f16, bf16, q8_0 and q4_0 with and without the Hadamard rotation llama.cpp applies to quantized caches,
# and two pairs without a compiled flash-attention kernel (q8_0 K with q4_0 V, q5_1). Flash attention on throughout,
# plus f16 with it off for speed.
# Each context scores SCORED tokens (chunks = 2 x SCORED / context), so every base file holds the same token count.
#   env S=<stock llama.cpp tree> M=<model.gguf> T=<dir with the texts> O=<out dir> CTXS="4096 8192" TEXTS="L1 L3"
#       DEPTHS=0,4096,8192 SCORED=16384 COMMIT=<repo commit> bash run_ka.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|qat_blockwise" > /dev/null && { echo "another run is active"; exit 1; }
S=${S:?}; M=${M:?}; T=${T:?}; O=${O:?}; COMMIT=${COMMIT:?}; CTXS=${CTXS:-4096 8192}; DEPTHS=${DEPTHS:-0,4096,8192}
TEXTS=${TEXTS:-L1 L3}; SCORED=${SCORED:-16384}; LC=$S/build-cuda/bin; [ -x $LC/llama-perplexity ] || LC=$S/build/bin
[ -d $HOME/cuda-12.6 ] && export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O
CFGS="f16:f16:f16: bf16:bf16:bf16: q8:q8_0:q8_0: q8norot:q8_0:q8_0:LLAMA_ATTN_ROT_DISABLE=1 q4:q4_0:q4_0: q4norot:q4_0:q4_0:LLAMA_ATTN_ROT_DISABLE=1 q8q4:q8_0:q4_0: q51:q5_1:q5_1:"
ppl() { local name=$1 env=$2; shift 2; env $env $LC/llama-perplexity -m $M -ngl 99 -fa on "$@" > $O/$name.out 2> $O/$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -m1 -o 'Mean    KLD: *[-0-9.]*' $O/$name.out), $(grep -m1 -o 'Same top p: *[0-9.]*' $O/$name.out), $(grep -m1 -o 'llama_kv_cache: size = .*' $O/$name.err | cut -c1-120)$(grep -q 'converting K and V to f16' $O/$name.err && echo ', FA converts K and V to f16')"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $S rev-parse --short HEAD) ($(git -C $S status --short --untracked-files=no | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader)"
echo "$(sha256sum $M | cut -c1-16) $(basename $M); $(for t in $TEXTS; do echo -n "$t $(sha256sum $T/$t.txt | cut -c1-16) "; done)"
echo "FA quants compiled: $(grep -E '^GGML_CUDA_FA_(ALL_)?QUANTS' $S/build-cuda/CMakeCache.txt $S/build/CMakeCache.txt 2>/dev/null | cut -d: -f2- | tr '\n' ' ')"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -lms 2000 > $O/clock.csv 2>&1 & CLK=$!
echo "== KLD $(date -u +%T)"
for c in $CTXS; do n=$(( 2 * SCORED / c )); for t in $TEXTS; do
  ppl base_${t}_c$c "" -f $T/$t.txt -c $c --chunks $n --kl-divergence-base $O/base_${t}_c$c.kld
  for x in $CFGS; do IFS=: read name k v env <<< "$x"
    ppl kld_${name}_${t}_c$c "$env" -f $T/$t.txt -c $c --chunks $n -ctk $k -ctv $v --kl-divergence-base $O/base_${t}_c$c.kld --kl-divergence
  done
  rm -f $O/base_${t}_c$c.kld
done; done
echo "== speed $(date -u +%T)"
for x in f16nofa:f16:f16: $CFGS; do IFS=: read name k v env <<< "$x"; fa=on; [ $name = f16nofa ] && fa=off
  env $env $LC/llama-bench -m $M -ngl 99 -fa $fa -ctk $k -ctv $v -p 512 -n 64 -d $DEPTHS -r 3 -o jsonl > $O/bench_$name.jsonl 2> $O/bench_$name.err; rc=$?
  echo "bench $name: exit $rc, $(grep -o '"n_prompt": [0-9]*, "n_gen": [0-9]*, "n_depth": [0-9]*\|"avg_ts": [0-9.]*' $O/bench_$name.jsonl | paste -sd' ' | cut -c1-400)"
done
kill $CLK
echo KA_DONE
} 2>&1 | tee -a $O/run_ka.log
