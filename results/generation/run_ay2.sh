#!/bin/bash
# PREDICTIONS AY1-AY6, clean rerun of run_ay.sh: its first try (gen51_try1) was not stopped and ran at the same time as the second, so gen51 timings mix two processes on one GPU (RESULTS.md section 55). Output in gen52; refuses to start if another run is active.
# exactness, memory, generation and prompts, plain BF16 against all weights coded.
set -uo pipefail
pgrep -f "run_ay.sh|llama-gqz-prof|llama-perplexity" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen52; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
PY=$HOME/compression/mixed-precision-quantization/.venv/bin/python; P=$LC/llama-gqz-prof; PP=$LC/llama-perplexity
HF=$W/hf_qwen25_15b; B=$W/q15-bf16.gguf; I=$W/q15-idx8.gguf; L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity llama-idx8-check -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || { grep -m4 error $O/build.log | cut -c1-170; exit 1; }
  echo "== files"
  [ -f $B ] || { $PY - "$HF" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
repo = "Qwen/Qwen2.5-1.5B-Instruct"
rev = HfApi().model_info(repo).sha
print("revision", rev)
snapshot_download(repo, revision=rev, local_dir=sys.argv[1], allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"])
PY
    echo "download exit $?"; ls -l $HF | awk '{print $5, $NF}'; head -3 $HF/LICENSE
    $PY $SRC/convert_hf_to_gguf.py $HF --outtype bf16 --outfile $B > $O/convert.log 2>&1; echo "convert exit $?"; }
  [ -f $I ] || { PYTHONPATH=$SRC/gguf-py $PY $HOME/compression/mixed-precision-quantization/scripts/idx8_gguf.py --stages export compress pack --src $B --work $W/idx8_q15 --out $I --df11pack $W/df11pack > $O/idx8.log 2>&1; echo "idx8 exit $?"; rm -f $W/idx8_q15/*.safetensors; }
  ls -l $B $I | awk '{print $5, $NF}'; sha256sum $B $I | sed 's#  .*/#  #'
  python3 -c "import os; print('idx8 / bf16 = %.4f%%' % (100 * os.path.getsize('$I') / os.path.getsize('$B')))"
  $LC/llama-idx8-check $I $B 4 > $O/idx8check.txt 2>&1; echo "idx8-check: exit $?, $(tail -1 $O/idx8check.txt | cut -c1-160)"
  echo "== every weight on the GPU"; env $L LLAMA_IDX8_CHECK=1 $P -m $I -f C1p.txt -np 8 -n 1 > $O/check.out 2> $O/check.err; rc=$?
  echo "check exit $rc: $(grep -c IDX8_CHECK $O/check.err) tensors, $(grep IDX8_CHECK $O/check.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"
  nvidia-smi --query-gpu=timestamp,clocks.gr,memory.used,temperature.gpu,utilization.gpu --format=csv -l 1 > $O/clock.csv 2>&1 &
  M=$!
  echo "== generation and prompts"
  run() { local l=$1 e=$2 m=$3; shift 3; env $e $P -m $m --no-mmap -f C1p.txt -ub 512 -r 3 "$@" > $O/$l.out 2> $O/$l.err; local rc=$?
    echo "$l: exit $rc, $(date -u +%T), tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), prompt $(grep -E 'round [0-9]+ prompt' $O/$l.out | sed -E 's/round ([0-9]+) prompt_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')gen $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')$(grep -m1 -oE 'CUDA0 model buffer size = +[0-9.]+ MiB' $O/$l.err)"; }
  for r in 1 2; do for v in "plain X=1 $B" "coded $L $I"; do set -- $v; n=$1; m=${@: -1}; e="${*:2:$#-2}"
    run ${n}_B0_r$r "$e" $m -np 32 -n 128 -c 512
    run ${n}_B_r$r "$e" $m -depth 4064 -np 32 -n 128 -c 4352
    run ${n}_C0_r$r "$e" $m -np 512 -n 1 -c 4608
    run ${n}_C_r$r "$e" $m -depth 4096 -np 512 -n 1 -c 4608; done; done
  kill $M
  echo "== KLD, batches of 1"; a=(-f C1p.txt -c 512 -b 1 -ub 1 --chunks 1 -ngl 99)
  $PP -m $B "${a[@]}" --kl-divergence-base $O/b.kld > $O/kl_base.log 2>&1; echo "base exit $?"
  env $L $PP -m $I "${a[@]}" --kl-divergence-base $O/b.kld --kl-divergence > $O/kl_coded.log 2>&1; echo "coded against plain, exit $?: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl_coded.log | tr -s ' ' | tr '\n' ' ')"; rm -f $O/b.kld
  echo AY_DONE
} 2>&1 | tee -a $O/run_ay2.log
