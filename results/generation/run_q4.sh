#!/bin/bash
# PREDICTIONS Q12. The build as it stands against the 1-warp library of run_q2.sh, in turn.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen17; mkdir -p $O; cd $W
CU=$HOME/cuda-12.6/lib64; export LD_LIBRARY_PATH=$CU:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; A=$W/mmvq_libs2; G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([l1_q8]=$L/Llama-3.2-1B-Instruct-Q8_0.gguf [l1_q4km]=$L/Llama-3.2-1B-Instruct-Q4_K_M.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf [q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [g2_q8]=$G/gemma-2-2b-it-Q8_0.gguf [g2_q4km]=$G/gemma-2-2b-it-Q4_K_M.gguf)
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1; shift; env "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  for r in 1 2 3; do for f in l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km; do
    a=(-m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2)
    go ${f}_new_r$r X=1 $P "${a[@]}"
    go ${f}_lib1_r$r LD_LIBRARY_PATH=$A/nw1:$LD_LIBRARY_PATH $P "${a[@]}"
  done; done
  for f in l1_q8 l1_q4km q15_q8 q15_q6 q15_q4km q15_iq4 g2_q8 g2_q4km; do env LLAMA_MMVQ_LOG=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np 32 -n 2 -c 512 -r 1 > /dev/null 2> $O/log_$f.err; echo "$f: $(grep -h 'MMVQ ' $O/log_$f.err | sed -E 's/.*MMVQ ([a-z0-9_A-Z]+) .*threads ([0-9]+), rows per block ([0-9]+).*/\1 T\2 rpb\3/' | sort -u | tr '\n' ';')"; done
  go bf16 X=1 $P -m model-bf16.gguf --no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 2
  echo Q4_DONE
} 2>&1 | tee $O/run_q4.log
