#!/bin/bash
# PREDICTIONS IN1-IN3, baseline on the Intel box. Run in the folder that holds the binaries, model-f16.gguf and C1p.txt.
set -uo pipefail
COMMIT=${COMMIT:?}; O=out_in1; mkdir -p $O; export GGML_OPENCL_PLATFORM="Intel(R) OpenCL Graphics"
P=./llama-gqz-prof; G=(-m model-f16.gguf --no-mmap -f C1p.txt -np 32 -n 32 -c 512 -r 2)
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
line() { echo "$1: exit $2, $(date -u +%T), tokens $(tok $O/$1.out), $(grep -E 'round [0-9]+ gen' $O/$1.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ') peak RSS $(grep -E 'Maximum resident' $O/$1.time | awk '{print $NF}') KiB"; }
go() { local l=$1 e=$2; shift 2; env $e /usr/bin/time -v -o $O/$l.time $P "${G[@]}" "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; line $l $rc; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, OpenCL, SSE 4.2"; clinfo 2>/dev/null | grep -E 'Device Name|Driver Version' | head -2; uptime; free -m | sed -n 2,3p; ldd $P | grep -c 'not found'
  for r in 1 2 3; do go gpu_r$r X=1 -ngl 99; done
  grep -E 'offloaded|Device 0|using device|GPU family|opencl|OpenCL' $O/gpu_r1.err | head -14 | cut -c1-130
  for r in 1 2; do go cpu_r$r X=1 -ngl 0 -t 4; done
  free -m | sed -n 2,3p; echo IN1_DONE
} 2>&1 | tee -a $O/run_in1.log
