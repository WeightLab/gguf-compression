#!/bin/bash
# PREDICTIONS G1-G3: GQZ2 read by llama.cpp with the model on the GPU (-ngl 99). Desktop, CUDA build of the gqz
# worktree (LC). The .gguf files are restored from the containers first and checked against the recorded sha256.
set -uo pipefail
LC=${LC:?}; W=${W:?}; T=$W/C1p.txt; O=$W/results; mkdir -p $O
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
sha() { grep -hE "models/$1.gguf$" ~/compression/gguf-models-ctl/model_sha256.txt ~/compression/gguf-models/model_sha256.txt $W/model_sha256.txt 2>/dev/null | head -1 | cut -c1-64; }
{ echo "$(date -u +%FT%TZ) llama.cpp $(git -C $LC/.. rev-parse --short HEAD) + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,display_mode,display_active --format=csv,noheader); text sha256 $(sha256sum $T | cut -c1-16)"
  for m in Q4_K_M Q8_0; do
    s=Llama-3.2-1B-Instruct-$m; z=~/compression/gguf-gpu/packed/${s}_B256.gqz; g=$W/$s.gguf
    rm -f $g; $LC/bin/llama-gqz-unpack $z $g 4 > /dev/null; rc=$?; echo "$s unpack: exit $rc"
    got=$(sha256sum $g | cut -c1-64); echo "$s.gguf restored: $([ "$got" = "$(sha $s)" ] && echo IDENTICAL to the recorded sha256 || echo "DIFFERENT ($got)")"
    C=(-f $T -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99)
    for k in gguf_mmap gguf_nommap gqz_stream gqz_full; do
      case $k in
        gguf_mmap) /usr/bin/time -v $LC/bin/llama-perplexity -m $g "${C[@]}" --kl-divergence-base $W/$k.kld > $O/g_${m}_$k.log 2>&1; rc=$?;;
        gguf_nommap) /usr/bin/time -v $LC/bin/llama-perplexity -m $g "${C[@]}" --load-mode none --kl-divergence-base $W/$k.kld > $O/g_${m}_$k.log 2>&1; rc=$?;;
        gqz_stream) /usr/bin/time -v $LC/bin/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/$k.kld > $O/g_${m}_$k.log 2>&1; rc=$?;;
        gqz_full) LLAMA_GQZ_FULL=1 /usr/bin/time -v $LC/bin/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/$k.kld > $O/g_${m}_$k.log 2>&1; rc=$?;;
      esac
      echo "$m $k: exit $rc, peak RSS $(grep 'Maximum resident' $O/g_${m}_$k.log | awk '{print $NF}') kB, $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $O/g_${m}_$k.log), offloaded $(grep -o 'offloaded [0-9]*/[0-9]* layers to GPU' $O/g_${m}_$k.log)"
    done
    for k in gguf_nommap gqz_stream gqz_full; do echo "$m logits $k vs gguf_mmap: $(cmp -s $W/gguf_mmap.kld $W/$k.kld && echo identical || echo DIFFERENT)"; done
    rm -f $W/*.kld
  done
  echo GPUSTREAMDONE
} 2>&1 | tee $O/run_gpu_stream.log
