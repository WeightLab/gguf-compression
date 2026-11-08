#!/bin/bash
# PREDICTIONS AZ1-AZ4. Three models (granite-3.1-1b-a400m, Qwen3-1.7B, OLMoE-1B-7B): download (revision printed),
# BF16 GGUF, idx8 GGUF, exactness, then plain against coded with the current patch (no MoE kernel yet).
set -uo pipefail
pgrep -f "run_ay2?.sh|llama-gqz-prof|llama-perplexity|llama-bench" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen53; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
PY=$HOME/compression/mixed-precision-quantization/.venv/bin/python; P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity; BB=$LC/llama-bench
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
prep() { local k=$1 repo=$2 rev=$3 HF=$W/hf_$1 B=$W/$1-bf16.gguf I=$W/$1-idx8.gguf
  echo "== $k: $repo"
  [ -f $B ] || { $PY - "$HF" "$repo" "$rev" <<'PY'
import sys
from huggingface_hub import snapshot_download
d, repo, rev = sys.argv[1:4]
print("revision", rev)
snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE*", "*.model"])
PY
    echo "download exit $?"; grep -m1 -i copyright $HF/LICENSE* 2>/dev/null | head -1
    $PY $SRC/convert_hf_to_gguf.py $HF --outtype bf16 --outfile $B > $O/convert_$k.log 2>&1; echo "convert exit $?"; rm -f $HF/*.safetensors; }
  [ -f $I ] || { PYTHONPATH=$SRC/gguf-py $PY $HOME/compression/mixed-precision-quantization/scripts/idx8_gguf.py --stages export compress pack --src $B --work $W/idx8_$k --out $I --df11pack $W/df11pack > $O/idx8_$k.log 2>&1; echo "idx8 exit $?"; rm -rf $W/idx8_$k/st $W/idx8_$k/df11; }
  ls -l $B $I | awk '{print $5, $NF}' | sed 's#.*/##; s#^#  #'; sha256sum $B $I | sed 's#  .*/#  #'
  python3 -c "import os; print('idx8 / bf16 = %.4f%%' % (100 * os.path.getsize('$I') / os.path.getsize('$B')))"
  $LC/llama-idx8-check $I $B 4 > $O/idx8check_$k.txt 2>&1; echo "idx8-check: exit $?, $(tail -1 $O/idx8check_$k.txt | cut -c1-160)"; }
gpucheck() { local k=$1; shift; env $L LLAMA_IDX8_CHECK=1 $P -m $W/$k-idx8.gguf -f C1p.txt -np 8 -n 1 "$@" > $O/check_$k.out 2> $O/check_$k.err; local rc=$?
  echo "gpu check $k: exit $rc, $(grep -c IDX8_CHECK $O/check_$k.err) tensors, $(grep IDX8_CHECK $O/check_$k.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
bench() { local l=$1 e=$2 m=$3; shift 3; env $e $BB -m $m -p 512 -n 128 -d 0,4096 -r 3 -fa 1 -o jsonl "$@" > $O/bench_$l.jsonl 2> $O/bench_$l.err; local rc=$?
  echo "bench $l: exit $rc, $(date -u +%T), $(python3 -c "
import json,sys
for l in open('$O/bench_$l.jsonl'):
    j=json.loads(l); print('p%d n%d d%d %.2f t/s;' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts']), end=' ')
" 2>/dev/null) $(grep -m1 -oE 'CUDA0 model buffer size = +[0-9.]+ MiB' $O/bench_$l.err)$(grep -m1 -iE 'out of memory|error' $O/bench_$l.err | cut -c1-120)"; }
tok() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -np 32 -n 64 -c 512 -r 2 "$@" > $O/tok_$l.out 2> $O/tok_$l.err; local rc=$?
  echo "tokens $l: exit $rc, $(grep -m1 '^tokens' $O/tok_$l.out | sha256sum | cut -c1-12), gen $(grep -E 'round [0-9]+ gen' $O/tok_$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
kld() { local l=$1 eb=$2 mb=$3 ec=$4 mc=$5; shift 5; local a=(-f C1p.txt -c 512 -b 1 -ub 1 --chunks 1 "$@")
  env $eb $PP -m $mb "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base_$l.log 2>&1; echo "kld base $l: exit $?"
  env $ec $PP -m $mc "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_coded_$l.log 2>&1; echo "kld $l: exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_coded_$l.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(free -g | awk '/Mem/{print $2 " GiB host"}')"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-idx8-check llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  # granite: MoE that fits the GPU
  prep granite ibm-granite/granite-3.1-1b-a400m-instruct 0da7a48b0276d500ce5922fd2b33944091fc6c09
  gpucheck granite
  tok granite_plain X=1 $W/granite-bf16.gguf; tok granite_coded "$L" $W/granite-idx8.gguf
  for r in 1 2; do bench granite_plain_r$r X=1 $W/granite-bf16.gguf; bench granite_coded_r$r "$L" $W/granite-idx8.gguf; done
  kld granite X=1 $W/granite-bf16.gguf "$L" $W/granite-idx8.gguf -ngl 99
  # Qwen3-1.7B: dense, BF16 larger than the GPU holds
  prep q3_17 Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
  gpucheck q3_17
  for n in 99 26 22 18; do bench q3_17_plain_ngl$n X=1 $W/q3_17-bf16.gguf -ngl $n; done
  for r in 1 2; do bench q3_17_coded_r$r "$L" $W/q3_17-idx8.gguf -ngl 99; done
  tok q3_17_coded "$L" $W/q3_17-idx8.gguf; tok q3_17_plain_cpu X=1 $W/q3_17-bf16.gguf -ngl 18
  kld q3_17 X=1 $W/q3_17-bf16.gguf "$L" $W/q3_17-idx8.gguf -ngl 99
  # OLMoE-1B-7B: MoE larger than the GPU
  prep olmoe allenai/OLMoE-1B-7B-0125-Instruct b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e
  bench olmoe_plain_otcpu X=1 $W/olmoe-bf16.gguf -ot exps=CPU
  bench olmoe_coded0_otcpu X=1 $W/olmoe-idx8.gguf -ot exps=CPU
  bench olmoe_coded_otcpu "$L" $W/olmoe-idx8.gguf -ot exps=CPU
  bench olmoe_coded_ngl6 "$L" $W/olmoe-idx8.gguf -ngl 6
  bench olmoe_plain_ngl4 X=1 $W/olmoe-bf16.gguf -ngl 4
  kld olmoe X=1 $W/olmoe-bf16.gguf X=1 $W/olmoe-idx8.gguf -ot exps=CPU
  kill $M
  echo AZ_DONE
} 2>&1 | tee -a $O/run_az.log
