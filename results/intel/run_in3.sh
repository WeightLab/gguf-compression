#!/bin/bash
# PREDICTIONS IN8-IN10. Binaries in this folder.
set -uo pipefail
COMMIT=${COMMIT:?}; O=out_in3; mkdir -p $O; export GGML_OPENCL_PLATFORM="Intel(R) OpenCL Graphics"
P=./llama-gqz-prof; L="LLAMA_IDX8_CL=1"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong, ([0-9]+) zero signs, ([0-9]+) flushed.*/\1 \2 \3 \4/' | awk '{w+=$1; x+=$2; z+=$3; f+=$4} END {print w, "weights,", x, "wrong,", z, "zero signs,", f, "flushed"}')"; }
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2 m=$3; env $e /usr/bin/time -v -o $O/$l.time $P -m $m --no-mmap -f C1p.txt -np 32 -n 32 -c 512 -r 2 -ngl 99 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(date -u +%T), tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ') peak RSS $(grep -E 'Maximum resident' $O/$l.time | awk '{print $NF}') KiB"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, OpenCL, SSE 4.2"; uptime; free -m | sed -n 2,3p; df -h . | tail -1 | cut -c30-
  echo "== mutant, 3 tensors"; env $L LLAMA_IDX8_CHECK=1 LLAMA_IDX8_CHECK_MAX=3 ./llama-gqz-prof-mut -m model-f16-idx8.gguf --no-mmap -f C1p.txt -np 8 -n 1 > $O/mut.out 2> $O/mut.err; rc=$?; echo "mutant exit $rc: $(cnt $O/mut.err)"
  echo "== speed"; for r in 1 2 3 4 5; do go f16_r$r X=1 model-f16.gguf; go idx8_r$r $L model-f16-idx8.gguf; done
  echo "== KLD"; a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99); ./llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; rc=$?; echo "base exit $rc"
  env X=1 ./llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_same.log 2>&1; rc=$?; echo "KLD F16 against itself, exit $rc: $(grep -A1 'KL Divergence' $O/kl_same.log | tail -1 | cut -c1-110)"
  env $L ./llama-perplexity -m model-f16-idx8.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_idx8.log 2>&1; rc=$?; echo "KLD coded against F16, exit $rc: $(grep -A1 'KL Divergence' $O/kl_idx8.log | tail -1 | cut -c1-110)"; rm -f c.kld
  echo "== profile"; mkdir -p $O/pf; (cd $O/pf; env $L ../../llama-gqz-prof-p -m ../../model-f16-idx8.gguf --no-mmap -f ../../C1p.txt -np 32 -n 8 -c 512 -r 1 -ngl 99 > p.out 2> p.err; rc=$?; echo "profile exit $rc"; rm -f cl_trace.json; gzip -f cl_profiling.csv)
  echo "== every weight"; t0=$(date +%s); env $L LLAMA_IDX8_CHECK=1 $P -m model-f16-idx8.gguf --no-mmap -f C1p.txt -np 8 -n 1 > $O/check.out 2> $O/check.err; rc=$?; echo "check exit $rc, $(( $(date +%s) - t0 )) s: $(cnt $O/check.err)"; grep IDX8_CHECK $O/check.err | gzip > $O/check_lines.txt.gz
  df -h . | tail -1 | cut -c30-; echo IN3_DONE
} 2>&1 | tee -a $O/run_in3.log
