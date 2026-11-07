#!/bin/bash
# PREDICTIONS AM1-AM5. Ideas from Strata (ATTRIBUTION.md), written here. b12 from run_aa.sh is not used: the base is the patch as it stands.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen39; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; BB=$LC/llama-batched-bench; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; A=$W/mm_libs; cp $K $O/k.orig
L="LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1"
variant() { local v=$1 s=$2; [ -n "$s" ] && sed -i "$s" $K
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-batched-bench -j4 > $O/build_$v.log 2>&1; local rc=$?; echo "build $v: exit $rc"; grep -m3 -E 'error' $O/build_$v.log | cut -c1-170
  if [ $rc = 0 ]; then mkdir -p $A/$v; cp -a $LC/libggml-cuda.so* $A/$v/; python3 $W/gen29/fused_static.py $A/$v/libggml-cuda.so.0 | sed "s/^/$v /"; fi; cp $O/k.orig $K; touch $K; return $rc; }
SH='s/^#define GQZ_SHFL 0/#define GQZ_SHFL 1/'; GT='s/^#define GQZ_FUSED_GLOBAL_TABLE 0/#define GQZ_FUSED_GLOBAL_TABLE 1/'; B12='s/^#define GQZ_FUSED_TABLE_BITS_PASCAL 11/#define GQZ_FUSED_TABLE_BITS_PASCAL 12/'
cnt() { echo "$(grep -c IDX8_CHECK $1) tensors, $(grep IDX8_CHECK $1 | sed -E 's/.*: ([0-9]+) weights, ([0-9]+) wrong.*/\1 \2/' | awk '{w+=$1; x+=$2} END {print w, "weights,", x, "wrong"}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, sm_61; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  variant am0 "" || exit 1
  variant amsh "$SH" || exit 1
  variant amgt "$GT" || exit 1
  variant amg12 "$GT;$B12" || exit 1
  variant amsg12 "$SH;$GT;$B12" || exit 1
  cmake --build $SRC/build-cuda --target llama-gqz-prof llama-batched-bench llama-perplexity -j4 > $O/build_restore.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo "== exact"; for v in amsh amg12 amsg12; do env $L LLAMA_IDX8_CHECK=1 LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m model-idx8.gguf -f C1p.txt -np 8 -n 1 > $O/chk_$v.out 2> $O/chk_$v.err; rc=$?; echo "check $v: exit $rc, $(cnt $O/chk_$v.err)"; done
  echo "== speed"; gen=(--no-mmap -f C1p.txt -np 32 -n 128 -c 512 -r 3)
  run() { local l=$1 v=$2 m=$3 e=$4; env $e LD_LIBRARY_PATH=$A/$v:$LD_LIBRARY_PATH $P -m $m "${gen[@]}" > $O/$l.out 2> $O/$l.err; local rc=$?; echo "$l: exit $rc, tokens $(grep -m1 '^tokens' $O/$l.out | sha256sum | cut -c1-12), $(grep -E 'round [0-9]+ gen' $O/$l.out | sed -E 's/.*round ([0-9]+).*median_token_ms ([0-9.]+).*/\1:\2/' | tr '\n' ' ')"; }
  for r in 1 2 3 4 5 6; do
    for v in am0 amsh; do run bf16_${v}_r$r $v model-bf16.gguf X=1; run f16_${v}_r$r $v model-f16.gguf X=1; done
    for v in am0 amsh amgt amg12 amsg12; do run idx8_${v}_r$r $v model-idx8.gguf "$L"; done
    for v in am0 amsg12; do run f16n_${v}_r$r $v model-f16n-idx8.gguf "$L"; done
  done
  echo "== prompts by size"; for r in 1 2 3; do for m in model-f16.gguf model-f32.gguf model-bf16.gguf; do l=pp_${m%.gguf}_r$r; $BB -m $m -c 4200 -b 4096 -ub 4096 -npp 128,256,384,512,640,768,896,1024,1280,1536,1792,2048,3072,4000 -ntg 1 -npl 1 > $O/$l.out 2> $O/$l.err; rc=$?; echo "$l: exit $rc"; done; done
  echo AM_DONE
} 2>&1 | tee -a $O/run_am.log
