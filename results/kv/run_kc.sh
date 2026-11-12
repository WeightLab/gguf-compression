#!/bin/bash
# PREDICTIONS KC (section 85). The stock llama.cpp tree built a second time, in its own build directory, with two more
# K-V pairs for flash attention's vector kernel (GGML_CUDA_FA_QUANTS += q8_0-q4_0, q8_0-q5_1); then the speed of those
# pairs by depth on the KA model, their KLD on L1 at context 4096, and K/V sensitivity on two more families
# (Qwen2.5-1.5B Q8_0, gemma-2-2b-it Q6_K) with the stock build.
#   env S=<stock llama.cpp tree> MQ3=<Qwen3 file> MQ25=<Qwen2.5 file> MG2=<gemma-2 file> T=<dir with L1.txt>
#       O=<out dir> COMMIT=<repo commit> bash run_kc.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|qat_blockwise" > /dev/null && { echo "another run is active"; exit 1; }
S=${S:?}; MQ3=${MQ3:?}; MQ25=${MQ25:?}; MG2=${MG2:?}; T=${T:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
OLD=$S/build-cuda/bin; NEW=$S/build-faq/bin; mkdir -p $O
QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q4_0;q8_0-q5_1"
ppl() { local name=$1 bin=$2 m=$3; shift 3; $bin/llama-perplexity -m $m -ngl 99 -fa on -f $T/L1.txt -c 4096 --chunks 8 "$@" > $O/$name.out 2> $O/$name.err; local rc=$?
  echo "$name: exit $rc, $(grep -m1 -o 'Mean    KLD: *[-0-9.]*' $O/$name.out), $(grep -m1 -o 'Same top p: *[0-9.]*' $O/$name.out)$(grep -q 'converting K and V to f16' $O/$name.err && echo ', FA converts K and V to f16')"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $S rev-parse --short HEAD) ($(git -C $S status --short --untracked-files=no | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*')"
for m in $MQ3 $MQ25 $MG2; do echo "$(sha256sum $m | cut -c1-16) $(basename $m)"; done
t0=$(date +%s)
cmake -S $S -B $S/build-faq -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF "-DGGML_CUDA_FA_QUANTS=$QUANTS" > $O/cmake_faq.log 2>&1 &&
  cmake --build $S/build-faq --target llama-perplexity llama-bench -j4 > $O/build_faq.log 2>&1; rc=$?
echo "build with FA quants $QUANTS: exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -lms 2000 > $O/clock.csv 2>&1 & CLK=$!
echo "== speed $(date -u +%T)"
for x in old:f16:f16 old:q8_0:q8_0 old:q8_0:q4_0 new:f16:f16 new:q8_0:q8_0 new:q8_0:q4_0 new:q8_0:q5_1; do IFS=: read b k v <<< "$x"
  bin=$OLD; [ $b = new ] && bin=$NEW; name=${b}_${k}_${v}
  $bin/llama-bench -m $MQ3 -ngl 99 -fa on -ctk $k -ctv $v -p 512 -n 64 -d 0,4096,8192 -r 3 -o jsonl > $O/bench_$name.jsonl 2> $O/bench_$name.err; rc=$?
  echo "bench $name: exit $rc, $(grep -o '"n_depth": [0-9]*\|"avg_ts": [0-9.]*' $O/bench_$name.jsonl | paste -sd' ' | cut -c1-300)$(grep -q 'converting K and V to f16' $O/bench_$name.err && echo ', FA converts K and V to f16')"
done
echo "== KLD, context 4096, L1 $(date -u +%T)"
for f in q3:$MQ3 q25:$MQ25 g2:$MG2; do IFS=: read tag m <<< "$f"
  ppl base_$tag $OLD $m --kl-divergence-base $O/base_$tag.kld
  for x in q8:q8_0:q8_0 q4:q4_0:q4_0 q8q4:q8_0:q4_0 q4q8:q4_0:q8_0; do IFS=: read name k v <<< "$x"
    ppl kld_${name}_$tag $OLD $m -ctk $k -ctv $v --kl-divergence-base $O/base_$tag.kld --kl-divergence
  done
  [ $tag = q3 ] && for x in q8q4:q8_0:q4_0 q8q51:q8_0:q5_1; do IFS=: read name k v <<< "$x"
    ppl kld_${name}new_$tag $NEW $m -ctk $k -ctv $v --kl-divergence-base $O/base_$tag.kld --kl-divergence
  done
  rm -f $O/base_$tag.kld
done
kill $CLK
echo KC_DONE
} 2>&1 | tee -a $O/run_kc.log
