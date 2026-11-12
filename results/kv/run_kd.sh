#!/bin/bash
# PREDICTIONS KD (section 86). Our patched tree's build-cuda rebuilt with q8_0-q4_0 in GGML_CUDA_FA_QUANTS (the default of
# gqz_stream.patch since 2026-11-12), f16 speed before and after, then autotune's KV step on three models.
#   env G=<patched llama.cpp tree> AT=<autotune.py> MQ3=<Qwen3 file> MQ25=<Qwen2.5 file> MG2=<gemma-2 file>
#       TXT=<C1p.txt> O=<out dir> COMMIT=<repo commit> bash run_kd.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize|mmvq_shapes|autotune" > /dev/null && { echo "another run is active"; exit 1; }
G=${G:?}; AT=${AT:?}; MQ3=${MQ3:?}; MQ25=${MQ25:?}; MG2=${MG2:?}; TXT=${TXT:?}; O=${O:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
B=$G/build-cuda; mkdir -p $O; export COMMIT
QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16"
bench() { $B/bin/llama-bench -m $MQ3 -ngl 99 -fa on -p 0 -n 64 -d 0,4096 -r 5 -o jsonl > $O/bench_f16_$1.jsonl 2> $O/bench_f16_$1.err; local rc=$?
  echo "bench f16 $1: exit $rc, $(grep -o '"n_depth": [0-9]*\|"avg_ts": [0-9.]*' $O/bench_f16_$1.jsonl | paste -sd' ')"; }
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; llama.cpp $(git -C $G rev-parse --short HEAD) + gqz_stream.patch; $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader); nvcc $(nvcc --version | grep -o 'release [0-9.]*')"
for m in $MQ3 $MQ25 $MG2 $TXT; do echo "$(sha256sum $m | cut -c1-16) $(basename $m)"; done
echo "before: $(grep -E '^GGML_CUDA_FA_QUANTS' $B/CMakeCache.txt); libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16)"
bench before
t0=$(date +%s)
cmake -S $G -B $B "-DGGML_CUDA_FA_QUANTS=$QUANTS" > $O/cmake.log 2>&1 &&
  cmake --build $B --target llama-bench llama-perplexity llama-gqz-prof llama-gqz-unpack llama-idx8-check llama-completion -j4 > $O/build.log 2>&1; rc=$?
echo "rebuild: exit $rc, $(( $(date +%s) - t0 )) s; after: $(grep -E '^GGML_CUDA_FA_QUANTS' $B/CMakeCache.txt); libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16)"
[ $rc = 0 ] || exit 1
bench after
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv -lms 2000 > $O/clock.csv 2>&1 & CLK=$!
echo "== autotune, whole run, Qwen3-1.7B $(date -u +%T)"
python3 $AT --bin $B/bin --model $MQ3 --text $TXT --out $O/q3 --no-kld > $O/q3.stdout 2> $O/q3.stderr; rc=$?
echo "autotune q3: exit $rc"
for x in q25:$MQ25 g2:$MG2; do IFS=: read tag m <<< "$x"
  echo "== autotune --kv-only $tag $(date -u +%T)"
  python3 $AT --bin $B/bin --model $m --text $TXT --out $O/$tag --kv-only > $O/$tag.stdout 2> $O/$tag.stderr; rc=$?
  echo "autotune $tag: exit $rc"
done
kill $CLK
for d in q3 q25 g2; do echo "== $d"; sed -n '/^## KV cache/,/^## Alerts/p' $O/$d/report.md; sed -n '/^## Alerts/,$p' $O/$d/report.md; grep "KV cache suggested" $O/$d/best_plain.env; done
echo KD_DONE
} 2>&1 | tee -a $O/run_kd.log
