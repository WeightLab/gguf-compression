#!/bin/bash
# AW follow-up: llama-bench samples one by one (JSON), to see the spread of the new path in section 53.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen49; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
BB=$LC/llama-bench; G=$W/../gguf-models/models
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, AW follow-up"
  for r in 1 2; do for f in Q6_K Q4_K_M; do for v in "g0 GQZ_FA_G6=0" "new X=1"; do set -- $v
    env $2 $BB -m $G/Qwen2.5-1.5B-Instruct-$f.gguf -p 0 -n 128 -d 4096 -ub 512 -fa 1 -r 5 -o json > $O/bench2_${f}_$1_r$r.json 2> $O/bench2_${f}_$1_r$r.err; rc=$?
    echo "$f $1 r$r exit $rc: $(python3 -c "import json,sys; d=json.load(open('$O/bench2_${f}_$1_r$r.json')); print(' '.join(f'{x:.2f}' for x in d[0]['samples_ts']))")"; done; done; done; echo AW2_DONE
} 2>&1 | tee -a $O/run_aw2.log
