#!/bin/bash
# PREDICTIONS AP1-AP2.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen42; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G=$W/../gguf-models/models; L=$W/../gqz_gpu
declare -A F=([q15_q6]=$G/Qwen2.5-1.5B-Instruct-Q6_K.gguf [q15_q4km]=$G/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf [q15_iq4]=$G/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf [q15_q8]=$G/Qwen2.5-1.5B-Instruct-Q8_0.gguf)
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  for r in 1 2 3; do for f in q15_q6 q15_q4km q15_iq4 q15_q8; do for np in 128 512; do
    l=${f}_${np}_mmq_r$r; $P -m ${F[$f]} --no-mmap -f C1p.txt -np $np -n 1 -c 1024 -ub 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, $(grep -E 'round 2 prompt' $O/$l.out | cut -c1-60)"
    l=${f}_${np}_off_r$r; env LLAMA_MMQ_OFF=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np $np -n 1 -c 1024 -ub 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, $(grep -E 'round 2 prompt' $O/$l.out | cut -c1-60)"
    l=${f}_${np}_time_r$r; env LLAMA_MMQ_OFF=1 GQZ_CUBLAS_TIME=1 $P -m ${F[$f]} --no-mmap -f C1p.txt -np $np -n 1 -c 1024 -ub 512 -r 3 > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc, $(grep -E 'round 2 prompt' $O/$l.out | cut -c1-60); $(grep -E '^GQZ_CUBLAS' $O/$l.err)"
  done; done; done
  echo AP_DONE
} 2>&1 | tee -a $O/run_ap.log
