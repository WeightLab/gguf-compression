#!/bin/bash
# PREDICTIONS BD1-BD4. Our kernels against llama.cpp at the same base commit (no patch) on files that mix quantizations; quantized MoE;
# mixed files with their BF16 tensors coded to idx8.
set -uo pipefail
pgrep -f "run_a[yz]2?.sh|run_b[abc].sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen57; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
MPQ=$HOME/compression/mixed-precision-quantization; U=$MPQ/work/llama.cpp/build-cuda/bin; PY=$MPQ/.venv/bin/python
P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench; UB=$U/llama-bench
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"; GM=$W/../gguf-models/models; GQ=$W/../gqz_gpu
declare -A F=([q15_q4km]=$GM/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4xs]=$GM/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [l1_q4km]=$GQ/Llama-3.2-1B-Instruct-Q4_K_M.gguf
  [g2_q4km]=$GM/gemma-2-2b-it-Q4_K_M.gguf [g2_iq4xs]=$GM/gemma-2-2b-it-IQ4_XS.gguf [k_q6k]=$MPQ/work/session_k_gguf/k_Q6_K_k-bf16.gguf
  [k_q4km]=$MPQ/work/session_k_gguf/k_Q4_K_M_k-exact.gguf [gr_q4km]=$W/granite-Q4_K_M.gguf [gr_q8]=$W/granite-Q8_0.gguf [ol_q4km]=$W/olmoe-Q4_K_M.gguf)
bench() { local l=$1 b=$2 m=$3; shift 3; $b -m $m -p 512 -n 128 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(date -u +%T), $(python3 -c "
import json
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d %.2f±%.2f t/s;' % (j['n_prompt'], j['n_gen'], j['avg_ts'], j['stddev_ts']), end=' ')
" 2>/dev/null)"; }
prof() { local l=$1 m=$2; shift 2; env LLAMA_PROF=1 GGML_CUDA_PROF=1 $P -m $m --no-mmap -f C1p.txt -np 32 -n 32 -r 1 "$@" > $O/prof_$l.out 2> $O/prof_$l.err; echo "prof $l: exit $?"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; reference llama.cpp 8f97d82da built without the patch ($(cd $MPQ/work/llama.cpp && git log --oneline -1 | cut -c1-12)); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-bench llama-idx8-check -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  echo "== quantize the MoE files (reference llama-quantize, CPU)"
  for q in Q4_K_M Q8_0; do [ -f $W/granite-$q.gguf ] || { $U/llama-quantize $W/granite-bf16.gguf $W/granite-$q.gguf $q 4 > $O/quantize_granite_$q.log 2>&1; echo "quantize granite $q: exit $?"; }; done
  [ -f $W/olmoe-Q4_K_M.gguf ] || { $U/llama-quantize $W/olmoe-bf16.gguf $W/olmoe-Q4_K_M.gguf Q4_K_M 4 > $O/quantize_olmoe_Q4_K_M.log 2>&1; echo "quantize olmoe Q4_K_M: exit $?"; }
  for k in "${!F[@]}"; do echo "file $k: $(stat -c %s ${F[$k]}) bytes, sha256 $(sha256sum ${F[$k]} | cut -c1-16)"; done
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  echo "== dense and MoE files on the GPU: ours against the reference, 2 rounds alternated"
  for r in 1 2; do for k in q15_q4km q15_iq4xs l1_q4km g2_q4km g2_iq4xs k_q6k k_q4km gr_q4km gr_q8; do
    bench ${k}_ours_r$r $BB ${F[$k]}; bench ${k}_ref_r$r $UB ${F[$k]}; done; done
  for r in 1 2; do bench ol_q4km_ours_r$r $BB ${F[ol_q4km]} -ngl 10; bench ol_q4km_ref_r$r $UB ${F[ol_q4km]} -ngl 10; done
  echo "== generation profile by type (ours)"
  for k in q15_q4km q15_iq4xs l1_q4km g2_q4km g2_iq4xs k_q6k k_q4km gr_q4km gr_q8; do prof $k ${F[$k]}; done
  echo "== mixed files with BF16 tensors coded to idx8"
  for k in l_T1_k-bf16_emb:session_l_gguf k_Q8_0_k-bf16:session_k_gguf; do n=${k%%:*}; d=${k##*:}; B=$MPQ/work/$d/$n.gguf; I=$W/mix_$n-idx8.gguf
    [ -f $I ] || { PYTHONPATH=$SRC/gguf-py $PY $MPQ/scripts/idx8_gguf.py --stages export compress pack --src $B --work $W/idx8_mix_$n --out $I --df11pack $W/df11pack > $O/idx8_$n.log 2>&1; echo "idx8 $n: exit $?"; rm -rf $W/idx8_mix_$n/st $W/idx8_mix_$n/df11; }
    echo "$n: $(stat -c %s $B) -> $(stat -c %s $I) bytes"
    $LC/llama-idx8-check $I $B 4 > $O/idx8check_$n.txt 2>&1; echo "idx8-check $n: exit $?, $(tail -1 $O/idx8check_$n.txt | cut -c1-120)"
    env $L LLAMA_IDX8_CHECK=1 $P -m $I -f C1p.txt -np 8 -n 1 > $O/check_$n.out 2> $O/check_$n.err; rc=$?
    echo "gpu check $n: exit $rc, $(grep -c IDX8_CHECK $O/check_$n.err) tensors, $(grep IDX8_CHECK $O/check_$n.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"
    for r in 1 2; do for v in "plain X=1 $B" "coded $L $I"; do set -- $v; t=$1; m=${@: -1}; e="${*:2:$#-2}"
      env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 3 > $O/tok_${n}_${t}_r$r.out 2> $O/tok_${n}_${t}_r$r.err
      echo "tokens ${n}_${t}_r$r: exit $?, $(grep -m1 '^tokens' $O/tok_${n}_${t}_r$r.out | sha256sum | cut -c1-12), gen $(grep -E 'round [0-9]+ gen' $O/tok_${n}_${t}_r$r.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done
    a=(-f C1p.txt -c 512 -b 1 -ub 1 --chunks 1 -ngl 99)
    $PP -m $B "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base_$n.log 2>&1; echo "kld base $n: exit $?"
    env $L $PP -m $I "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_$n.log 2>&1; echo "kld $n coded against uncoded: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_$n.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld
  done
  kill $M
  echo BD_DONE
} 2>&1 | tee -a $O/run_bd.log
