#!/bin/bash
# AT3 follow-up 2: CPU reference (no CUDA device visible) against the GPU with and without the split of keys.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen46; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
PP=$LC/llama-perplexity; M=$W/../gguf-models/models/Qwen2.5-1.5B-Instruct-Q6_K.gguf
a=(-f C1p.txt -c 2048 -b 2048 -ub 512 --chunks 1 -t 4)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, AT3 follow-up 2"
  CUDA_VISIBLE_DEVICES= $PP -m $M "${a[@]}" -ngl 0 --kl-divergence-base $O/cpu.kld > $O/kl3_cpu_base.log 2>&1; echo "CPU base exit $?"
  for v in "gpu_pb2 GQZ_FA_PB_MAX=2" "gpu_pb1 GQZ_FA_PB_MAX=1" "gpu_up GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=-1"; do set -- $v; c=$1; shift
    env "$@" $PP -m $M "${a[@]}" -ngl 99 --kl-divergence-base $O/cpu.kld --kl-divergence > $O/kl3_$c.log 2>&1; rc=$?
    echo "$c exit $rc: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl3_$c.log | tr -s ' ' | tr '\n' ' ')"; done; rm -f $O/cpu.kld; echo AT3_DONE
} 2>&1 | tee -a $O/run_at3.log
