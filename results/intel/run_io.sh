#!/bin/bash
# PREDICTIONS IO1-IO3. Binaries in this folder.
set -uo pipefail
COMMIT=${COMMIT:?}; O=out_io; mkdir -p $O; export GGML_OPENCL_PLATFORM="Intel(R) OpenCL Graphics" LLAMA_IDX8_CL=1
P=./llama-gqz-prof; M=model-f16-idx8.gguf
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
go() { local l=$1 o=$2; env GQZ_CL_IDX8_OPTS="$o" $P -m $M --no-mmap -f C1p.txt -np 32 -n 16 -c 512 -r 2 -ngl 99 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; grep -m1 -E 'error:' $O/$l.err | cut -c1-150; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, OpenCL, SSE 4.2"; uptime
  for r in 1 2 3; do go base_r$r ""; go u32_r$r "-D GQZ_U32"; go sm32_r$r "-D GQZ_SM32"; go x4_r$r "-D GQZ_X4"; go all_r$r "-D GQZ_U32 -D GQZ_SM32 -D GQZ_X4"; done
  for c in "u32:-D GQZ_U32" "all:-D GQZ_U32 -D GQZ_SM32 -D GQZ_X4"; do n=${c%%:*}; o=${c#*:}; env GQZ_CL_IDX8_OPTS="$o" LLAMA_IDX8_CHECK=1 LLAMA_IDX8_CHECK_MAX=3 $P -m $M --no-mmap -f C1p.txt -np 8 -n 1 > $O/chk_$n.out 2> $O/chk_$n.err; rc=$?; echo "check $n: exit $rc, $(cnt $O/chk_$n.err)"; done
  echo IO_DONE
} 2>&1 | tee -a $O/run_io.log
