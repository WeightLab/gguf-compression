#!/bin/bash
# PREDICTIONS BF1-BF4. Binaries and models in this folder. The conversion to F16 is llama.cpp's way, with GQZ_CL_BF16=0.
set -uo pipefail
COMMIT=${COMMIT:?}; O=out_bf; mkdir -p $O; export GGML_OPENCL_PLATFORM="Intel(R) OpenCL Graphics"
P=./llama-gqz-prof; L="LLAMA_IDX8_CL=1"; CONV="GQZ_CL_BF16=0"
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong, ([0-9]+) zero signs, ([0-9]+) flushed.*/\1 \2 \3 \4/' | awk '{w+=$1; x+=$2; z+=$3; f+=$4} END {print w, "weights,", x, "wrong,", z, "zero signs,", f, "flushed"}')"; }
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2 m=$3; env $e /usr/bin/time -v -o $O/$l.time $P -m $m --no-mmap -f C1p.txt -np 32 -n 32 -c 512 -r 2 -ngl 99 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(date -u +%T), tokens $(tok $O/$l.out), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ') peak RSS $(grep -E 'Maximum resident' $O/$l.time | awk '{print $NF}') KiB"; grep -m1 -E 'error:|GGML_ASSERT|no kernel|reads BF16' $O/$l.err | cut -c1-170; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, OpenCL, SSE 4.2"; clinfo 2>/dev/null | grep -E 'Device Name|Driver Version' | head -2; uptime; free -m | sed -n 2,3p; df -h . | tail -1 | cut -c30-
  echo "== mutant, 3 tensors"; env $L LLAMA_IDX8_CHECK=1 LLAMA_IDX8_CHECK_MAX=3 ./llama-gqz-prof-mut -m model-idx8.gguf --no-mmap -f C1p.txt -np 8 -n 1 > $O/mut.out 2> $O/mut.err; rc=$?; echo "mutant exit $rc: $(cnt $O/mut.err)"
  echo "== speed"; for r in 1 2 3 4 5; do go conv_r$r $CONV model-bf16.gguf; go raw_r$r X=1 model-bf16.gguf; go idx8_r$r $L model-idx8.gguf; done
  echo "== KLD at batch 1, against the same file on the CPU"; a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4); ./llama-perplexity -m model-bf16.gguf "${a[@]}" -ngl 0 --load-mode none --kl-divergence-base c.kld > $O/kl_base.log 2>&1; rc=$?; echo "CPU base exit $rc"
  ./llama-perplexity -m model-bf16.gguf "${a[@]}" -ngl 0 --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_cpu.log 2>&1; rc=$?; echo "CPU against itself, exit $rc: $(grep -A1 'KL Divergence' $O/kl_cpu.log | tail -1 | cut -c1-110)"
  env $CONV ./llama-perplexity -m model-bf16.gguf "${a[@]}" -ngl 99 --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_conv.log 2>&1; rc=$?; echo "converted to F16, exit $rc: $(grep -A1 'KL Divergence' $O/kl_conv.log | tail -1 | cut -c1-110)"
  ./llama-perplexity -m model-bf16.gguf "${a[@]}" -ngl 99 --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_raw.log 2>&1; rc=$?; echo "kept as BF16, exit $rc: $(grep -A1 'KL Divergence' $O/kl_raw.log | tail -1 | cut -c1-110)"
  env $L ./llama-perplexity -m model-idx8.gguf "${a[@]}" -ngl 99 --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl_idx8.log 2>&1; rc=$?; echo "all coded, exit $rc: $(grep -A1 'KL Divergence' $O/kl_idx8.log | tail -1 | cut -c1-110)"; rm -f c.kld
  echo "== prompt of 128 tokens"; for v in "conv $CONV model-bf16.gguf" "raw X=1 model-bf16.gguf" "idx8 $L model-idx8.gguf"; do set -- $v; env $2 $P -m $3 --no-mmap -f C1p.txt -np 128 -n 1 -c 512 -r 2 -ngl 99 > $O/pp_$1.out 2> $O/pp_$1.err; rc=$?; echo "$1 exit $rc: $(grep -E 'round 1' $O/pp_$1.out | head -1 | cut -c1-70)"; done
  echo "== every weight"; t0=$(date +%s); env $L LLAMA_IDX8_CHECK=1 $P -m model-idx8.gguf --no-mmap -f C1p.txt -np 8 -n 1 > $O/check.out 2> $O/check.err; rc=$?; echo "check exit $rc, $(( $(date +%s) - t0 )) s: $(cnt $O/check.err)"; grep IDX8_CHECK $O/check.err | gzip > $O/check_lines.txt.gz
  df -h . | tail -1 | cut -c30-; echo BF_DONE
} 2>&1 | tee -a $O/run_bf.log
