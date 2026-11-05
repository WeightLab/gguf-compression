#!/bin/bash
# PREDICTIONS Q1-Q7: real generation, prompt to output. Desktop, CUDA build; W holds C1p.txt, model-bf16.gguf, model-f16.gguf, bf16.gqz, f16.gqz, model-idx8.gguf. Generated tokens in the logs, timings by round.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen1; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof
# label, env, then gqz-prof's arguments; its stdout to label.out, stderr to label.err
go() { local l=$1 e=$2; shift 2; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-150), $(grep -E 'round [0-9]+ prompt' $O/$l.out | tail -1 | cut -c1-70)"; }
path_env() { case $1 in gguf|f16gguf) echo X=1;; live|f16live) echo LLAMA_GQZ_LIVE=1;; slot) echo LLAMA_GQZ_LIVE=1;; fused) echo "LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1";; gqz) echo X=1;; esac; }
path_file() { case $1 in gguf) echo "model-bf16.gguf --no-mmap";; f16gguf) echo "model-f16.gguf --no-mmap";; live|gqz) echo bf16.gqz;; f16live) echo f16.gqz;; slot|fused) echo model-idx8.gguf;; esac; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(lscpu | grep 'Model name' | sed 's/.*: *//')"
  # A. generation, each path in turn
  for r in 1 2 3; do for p in gguf slot fused live gqz f16gguf f16live; do
    go A_${p}_r$r "$(path_env $p)" -m $(path_file $p) -f C1p.txt -np 32 -n 128 -c 512 -r 3
  done; done
  # the application itself, temperature 0, and gqz-prof on the same prompt
  for p in gguf fused; do
    go A2_$p "$(path_env $p)" -m $(path_file $p) -f prompt32.txt -np 0 -n 128 -c 512
    env $(path_env $p) $LC/llama-completion -m $(echo $(path_file $p) | cut -d' ' -f1) -f prompt32.txt -n 128 -c 512 -ngl 99 -t 4 --temp 0 --top-k 1 --ignore-eos -no-cnv --no-display-prompt > $O/completion_$p.txt 2> $O/completion_$p.err; rc=$?; echo "completion $p: exit $rc, $(sha256sum $O/completion_$p.txt | cut -c1-16), $(grep -E 'eval time' $O/completion_$p.err | tail -2 | cut -c1-110 | tr '\n' ' ')"
  done
  # B. where the time goes: host phases and nodes, with a wait after each node
  for p in gguf slot fused live; do
    go B_${p}_gen "$(path_env $p) LLAMA_PROF=1 GGML_CUDA_PROF=1" -m $(path_file $p) -f C1p.txt -np 32 -n 64 -c 512
    go B_${p}_prompt "$(path_env $p) LLAMA_PROF=1 GGML_CUDA_PROF=1" -m $(path_file $p) -f C1p.txt -np 512 -n 1 -c 1024
    go B_${p}_hostonly "$(path_env $p) LLAMA_PROF=1" -m $(path_file $p) -f C1p.txt -np 32 -n 64 -c 512
  done
  # C. variations
  for p in gguf slot fused; do
    for np in 32 128 512 2048; do for ub in 32 128 512; do
      go C_${p}_np${np}_ub$ub "$(path_env $p)" -m $(path_file $p) -f C1p.txt -np $np -n 16 -c 4096 -b 2048 -ub $ub -r 3
    done; done
    for c in 128 512 2048 8192; do
      np=$((c - 72)); go C_${p}_full$c "$(path_env $p)" -m $(path_file $p) -f C1p.txt -np $np -n 64 -c $c -b 2048 -ub 512 -r 2
    done
    for t in 1 2 4; do
      go C_${p}_t$t "$(path_env $p)" -m $(path_file $p) -f C1p.txt -np 32 -n 64 -c 512 -t $t -r 2
    done
  done
  # D. below 1.0x at batch 512: paths in turn, 15 processes, 4 passes each; the first pass of a process read apart
  for r in $(seq 1 15); do for p in gguf gqz slot; do
    go D_last_${p}_r$r "$(path_env $p)" -m $(path_file $p) -f C1p.txt -np 512 -n 1 -c 1024 -r 4
    go D_all_${p}_r$r "$(path_env $p)" -m $(path_file $p) -f C1p.txt -np 512 -n 1 -c 1024 -r 4 --all-logits
  done; done
  echo GENDONE
} 2>&1 | tee $O/run_gen.log
