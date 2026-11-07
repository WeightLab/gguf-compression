#!/bin/bash
# PREDICTIONS IN4-IN7. Binaries in this folder: llama-gqz-prof, llama-gqz-prof-p (profiling build), llama-perplexity.
set -uo pipefail
COMMIT=${COMMIT:?}; O=out_in2; mkdir -p $O; export GGML_OPENCL_PLATFORM="Intel(R) OpenCL Graphics"
P=./llama-gqz-prof; G=(-m model-f16.gguf --no-mmap -f C1p.txt -np 32 -n 32 -c 512 -r 2 -ngl 99)
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
line() { echo "$1: exit $2, $(date -u +%T), tokens $(tok $O/$1.out), $(grep -E 'round [0-9]+ gen' $O/$1.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
go() { local l=$1 e=$2; shift 2; env $e $P "${G[@]}" "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; line $l $rc; grep -m2 -E 'compile error|error:' $O/$l.err | cut -c1-160; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, OpenCL, SSE 4.2"; uptime; free -m | sed -n 2,3p; df -h . | tail -1 | cut -c30-
  V=("base X=1" "b1 GQZ_CL_1ROW=1" "f1 GQZ_CL_FA=1" "f3 GQZ_CL_FA=3" "all GQZ_CL_1ROW=1:GQZ_CL_FA=3")
  for r in 1 2 3; do for v in "${V[@]}"; do set -- $v; go $1_r$r "$(echo $2 | tr : ' ')"; done; done
  echo "== kernels"; for v in "${V[@]}"; do set -- $v; mkdir -p $O/p_$1; (cd $O/p_$1; env $(echo $2 | tr : ' ') ../../llama-gqz-prof-p -m ../../model-f16.gguf --no-mmap -f ../../C1p.txt -np 32 -n 8 -c 512 -r 1 -ngl 99 > p.out 2> p.err; rc=$?; echo "$1 profile exit $rc"; rm -f cl_trace.json; gzip -f cl_profiling.csv); done
  echo "== KLD"; a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99 --no-mmap); ./llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; rc=$?; echo "base exit $rc"
  env GQZ_CL_1ROW=1 GQZ_CL_FA=3 ./llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_all.log 2>&1; rc=$?; echo "KLD exit $rc: $(grep -A1 'KL Divergence' $O/kl_all.log | tail -1 | cut -c1-110)"; rm -f c.kld
  echo IN2_DONE
} 2>&1 | tee -a $O/run_in2.log
