#!/bin/bash
# PREDICTIONS LW: section 43's last run (run_iq.sh) with llama.cpp v1.0.0 + gqz_stream_v1.patch (build_cl_v1.sh), on the
# Intel box. Run in a folder holding the new binaries (llama-gqz-prof, llama-gqz-prof-mut, llama-perplexity) and the two
# models; OLD is section 43's llama-gqz-prof (8f97d82da + patch at 1d182f4), TXT is C1p.txt.
#   env COMMIT=<repo commit> OLD=<old llama-gqz-prof> TXT=<C1p.txt> bash run_lw.sh
set -uo pipefail
COMMIT=${COMMIT:?}; OLD=${OLD:?}; TXT=${TXT:?}; O=out_lw; mkdir -p $O; export GGML_OPENCL_PLATFORM="Intel(R) OpenCL Graphics"
P=./llama-gqz-prof; L="LLAMA_IDX8_CL=1"; ORIG="GQZ_CL_FA=0 GQZ_CL_1ROW=0"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong, ([0-9]+) zero signs, ([0-9]+) flushed.*/\1 \2 \3 \4/' | awk '{w+=$1; x+=$2; z+=$3; f+=$4} END {print w, "weights,", x, "wrong,", z, "zero signs,", f, "flushed"}')"; }
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
# label, binary, env, model
go() { local l=$1 b=$2 e=$3 m=$4; env $e /usr/bin/time -v -o $O/$l.time $b -m $m --no-mmap -f $TXT -np 32 -n 32 -c 512 -r 2 -ngl 99 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(date -u +%T), tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ') peak RSS $(grep -E 'Maximum resident' $O/$l.time | awk '{print $NF}') KiB"; grep -m1 -E 'error|ERROR' $O/$l.err | cut -c1-150; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp v1.0.0 + gqz_stream_v1.patch, OpenCL, SSE 4.2; old binary 8f97d82da + patch at 1d182f4"
  clinfo 2>/dev/null | grep -E 'Device Name|Driver Version' | head -2; uptime; free -m | sed -n 2,3p; df -h . | tail -1 | cut -c30-
  for f in $P ./llama-gqz-prof-mut ./llama-perplexity $OLD model-f16.gguf model-f16-idx8.gguf $TXT; do echo "$(sha256sum $f | cut -c1-16) $(basename $f)"; done
  echo "== mutant, 3 tensors"; env $L LLAMA_IDX8_CHECK=1 LLAMA_IDX8_CHECK_MAX=3 ./llama-gqz-prof-mut -m model-f16-idx8.gguf --no-mmap -f $TXT -np 8 -n 1 > $O/mut.out 2> $O/mut.err; rc=$?; echo "mutant exit $rc: $(cnt $O/mut.err)"
  echo "== speed"; for r in 1 2 3; do
    go orig_r$r $P "$ORIG" model-f16.gguf; go f16_r$r $P X=1 model-f16.gguf; go idx8_r$r $P $L model-f16-idx8.gguf
    go old_orig_r$r $OLD "$ORIG" model-f16.gguf; go old_f16_r$r $OLD X=1 model-f16.gguf; go old_idx8_r$r $OLD $L model-f16-idx8.gguf; done
  echo "== KLD at batch 1"; a=(-f $TXT -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99); env $ORIG ./llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; rc=$?; echo "base exit $rc"
  ./llama-perplexity -m model-f16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_f16.log 2>&1; rc=$?; echo "KLD new kernels against llama.cpp's, exit $rc: $(grep -A1 'KL Divergence' $O/kl_f16.log | tail -1 | cut -c1-110)"
  env $L ./llama-perplexity -m model-f16-idx8.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_idx8.log 2>&1; rc=$?; echo "KLD coded against llama.cpp's, exit $rc: $(grep -A1 'KL Divergence' $O/kl_idx8.log | tail -1 | cut -c1-110)"; rm -f c.kld
  echo "== every weight"; t0=$(date +%s); env $L LLAMA_IDX8_CHECK=1 $P -m model-f16-idx8.gguf --no-mmap -f $TXT -np 8 -n 1 > $O/check.out 2> $O/check.err; rc=$?; echo "check exit $rc, $(( $(date +%s) - t0 )) s: $(cnt $O/check.err)"; grep IDX8_CHECK $O/check.err | gzip > $O/check_lines.txt.gz
  df -h . | tail -1 | cut -c30-; echo LW_DONE
} 2>&1 | tee -a $O/run_lw.log
