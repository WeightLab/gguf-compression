#!/bin/bash
# PREDICTIONS S15, more rounds: 5 processes each left the difference inside the spread of one build. Same libraries as run_z.sh, in turn, with the GPU's clock logged.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen25; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}; P=$LC/llama-gqz-prof; A=$W/mm_libs
gen=(-m model-bf16.gguf --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -l 1 > $O/s15b_clock.csv 2>&1 &
  M=$!
  for r in $(seq 1 15); do for v in pad0 pad; do l=s15b_${v}_r$r; echo "$(date -u +%T) start $l" >> $O/s15b_times.txt; env LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P "${gen[@]}" > $O/$l.out 2> $O/$l.err; rc=$?; echo "$(date -u +%T) end $l" >> $O/s15b_times.txt; echo "$l: exit $rc, $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; done; done
  kill $M; echo Z2_DONE
} 2>&1 | tee -a $O/run_z2.log
