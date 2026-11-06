#!/bin/bash
# PREDICTIONS Z1-Z3. Default as it stands; occ6 with __launch_bounds__(256, 6); same in a multi-architecture build. b12 from run_aa.sh.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen28; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; D=$SRC/ggml/src/ggml-cuda; K=$D/idx8-kernels.inc; A=$W/mm_libs; KR=$W/gen23/kernel_resources.py; CL=$W/clean; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
bld() { local v=$1; cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > $O/build_$v.log 2>&1; local rc=$?; echo "build $v: exit $rc"; [ $rc = 0 ] && { mkdir -p $A/$v; cp -a $LC/libggml-cuda.so* $A/$v/; }; return $rc; }
sumcheck() { local l=$1 lib=$2 m=$3; env $L LLAMA_IDX8_SHAPE=1 LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$lib:$LD_LIBRARY_PATH ${4:-$P} -m $m -f C1p.txt -np 8 -n 1 > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, $(grep -c IDX8_CHECK $O/$l.err) tensors, $(grep IDX8_CHECK $O/$l.err | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}'); $(grep IDX8_SHAPE $O/$l.err | awk '{print "grid", $9, "shared", $11}' | sort | uniq -c | awk '{n=$3; c[n]+=$1} END {for (n in c) printf "%s blocks: %d tensors; ", n, c[n]}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  bld def || exit 1
  sed -i 's/^#define GQZ_FUSED_BOUNDS$/#define GQZ_FUSED_BOUNDS __launch_bounds__(256, 6)/' $K; bld occ6; rc=$?; cp $O/k.orig $K; touch $K; [ $rc = 0 ] || exit 1
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo "== static"; for v in def occ6; do python3 $KR $A/$v/libggml-cuda.so.0 $O/static_$v.tsv fused_mmvf_idx8; grep -E 'v3g16|idx8_f16' $O/static_$v.tsv | cut -c1-90 | sed "s/^/$v /"; done
  python3 $W/gen23/kernel_frames.py $A/occ6/libggml-cuda.so.0 $O/frames_occ6.tsv 2>&1 | tail -1 | cut -c1-90; grep -E 'v3g16|idx8_f16' $O/frames_occ6.tsv | cut -c1-90
  echo "== Z1 checks"; for m in model-idx8.gguf model-f16-idx8.gguf model-f16n-idx8.gguf; do sumcheck check_def_$m $A/def $m; done
  echo "== multi-architecture"; cp $D/idx8-kernels.inc $D/idx8-live.cu $CL/ggml/src/ggml-cuda/; t0=$(date +%s); cmake --build $CL/build-cuda --target llama-gqz-prof -j4 > $O/clean_build.log 2>&1; rc=$?; echo "clean build exit $rc, $(( $(date +%s) - t0 )) s"
  CB=$CL/build-cuda/bin; cuobjdump -sass -fun fused_mmvf_idx8_v3g16 $CB/libggml-cuda.so.0 2>/dev/null > $O/sass_multi_v3g16.txt
  python3 - $O/sass_multi_v3g16.txt <<'PY'
import re, sys
for sec in re.split(r"(?=\n\s*Fatbin (?:elf|ptx) code:)", open(sys.argv[1]).read()):
    a = re.search(r"arch = (\S+)", sec)
    if a and "/*" in sec:
        print(a[1], "immediates 0x7ff/0x800:", len(re.findall(r"0x(?:7ff|800)\b", sec)), "; 0xfff/0x1000:", len(re.findall(r"0x(?:fff|1000)\b", sec)))
PY
  for m in model-idx8.gguf model-f16n-idx8.gguf; do sumcheck check_multi_$m $CB $m $CB/llama-gqz-prof; done
  echo "== speed"
  gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local l=$1 v=$2 m=$3 g=$4 e=${5:-$L} bl=(); [ "$g" != 0 ] && bl=(LLAMA_IDX8_BLOCKS=$g); env $e "${bl[@]}" LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6; do
    run bf16_old_r$r b12 model-idx8.gguf 24; run bf16_def_r$r def model-idx8.gguf 0; run bf16_occ6g36_r$r occ6 model-idx8.gguf 36; run bf16_occ6g30_r$r occ6 model-idx8.gguf 30
    run f16_old_r$r b12 model-f16-idx8.gguf 24; run f16_def_r$r def model-f16-idx8.gguf 0
    run f16n_old_r$r b12 model-f16n-idx8.gguf 24; run f16n_def_r$r def model-f16n-idx8.gguf 0; run f16n_occ6g30_r$r occ6 model-f16n-idx8.gguf 30
    run bf16_mmv_r$r def model-bf16.gguf 0 X=1; run f16n_mmv_r$r def model-f16n.gguf 0 X=1
  done
  echo AC_DONE
} 2>&1 | tee -a $O/run_ac.log
