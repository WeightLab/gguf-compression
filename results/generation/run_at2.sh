#!/bin/bash
# AT3 follow-up: which setting breaks exactness on Qwen2.5 Q6_K (6 query heads per KV head). Base = upstream behaviour.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen46; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
PP=$LC/llama-perplexity; M=$W/../gguf-models/models/Qwen2.5-1.5B-Instruct-Q6_K.gguf
UP="GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=-1"; a=(-f C1p.txt -c 2048 -b 2048 -ub 512 --chunks 1 -ngl 99)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, AT3 follow-up"
  env $UP $PP -m $M "${a[@]}" --kl-divergence-base $O/c.kld > $O/kl2_base.log 2>&1; echo "base exit $?"
  for v in "upagain $UP" "uppb1 GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=1" "uppb2 GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=2" "s49 GQZ_FA_PB_MAX=-1" "s49pb1 GQZ_FA_PB_MAX=1" "s49pb2 GQZ_FA_PB_MAX=2" "s49pb3 GQZ_FA_PB_MAX=3"; do set -- $v; c=$1; shift
    env "$@" $PP -m $M "${a[@]}" --kl-divergence-base $O/c.kld --kl-divergence > $O/kl2_$c.log 2>&1; rc=$?
    echo "$c exit $rc: $(grep -E 'Mean    KLD|Maximum KLD|Same top' $O/kl2_$c.log | tr -s ' ' | tr '\n' ' ')"; done; rm -f $O/c.kld; echo AT2_DONE
} 2>&1 | tee -a $O/run_at2.log
