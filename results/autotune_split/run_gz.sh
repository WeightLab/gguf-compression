#!/bin/bash
# PREDICTIONS GZ (section 92). The two split models of sections 90-91 in our lossless container (GQZ2, gguf_pack.py),
# checked byte for byte (Python unpack and llama.cpp's llama-gqz-unpack), then timed: the .gguf, the .gqz decoded at
# load, and the .gqz kept coded in VRAM (LLAMA_GQZ_LIVE=1), at autotune's -ngl and one and two layers more; rounds
# alternated; GPU memory read by nvidia-smi while each bench runs.
#   env [PY=<python with numpy, zstandard>] B=<build dir> PK=<gguf_pack.py> MOE=<file> DENSE=<file> NGL_MOE=8 NGL_DENSE=19 W=<work dir for .gqz>
#       O=<out dir> COMMIT=<repo commit> [TAGS="moe dense"] bash run_gz.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-server|autotune\.py" > /dev/null && { echo "another run is active"; exit 1; }
PY=${PY:-python3}; B=${B:?}; PK=${PK:?}; MOE=${MOE:?}; DENSE=${DENSE:?}; NGL_MOE=${NGL_MOE:?}; NGL_DENSE=${NGL_DENSE:?}; W=${W:?}; O=${O:?}; COMMIT=${COMMIT:?}; TAGS=${TAGS:-moe dense}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O $W
{
echo "$(date -u +%FT%TZ) repo commit $COMMIT; libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); python $($PY --version)"
for x in moe:$MOE dense:$DENSE; do IFS=: read tag m <<< "$x"; [[ " $TAGS " == *" $tag "* ]] || continue
  orig=$(sha256sum $m | cut -d' ' -f1); echo "== $tag $(basename $m) $(stat -c %s $m) bytes, sha256 ${orig:0:16}"
  t0=$(date +%s); $PY $PK pack $m $W/$tag.gqz --json $O/pack_$tag.json > $O/pack_$tag.log 2>&1; rc=$?
  echo "pack: exit $rc, $(( $(date +%s) - t0 )) s, $(stat -c %s $W/$tag.gqz) bytes ($(python3 -c "print(f'{100*$(stat -c %s $W/$tag.gqz)/$(stat -c %s $m):.2f}')") %)"
  t0=$(date +%s); $PY $PK unpack $W/$tag.gqz $W/$tag.py.gguf > $O/unpack_$tag.log 2>&1; rc=$?
  s=$(sha256sum $W/$tag.py.gguf | cut -d' ' -f1); echo "python unpack: exit $rc, $(( $(date +%s) - t0 )) s, $([ "$s" = "$orig" ] && echo EQUAL || echo DIFFERENT ${s:0:16})"; rm -f $W/$tag.py.gguf
  t0=$(date +%s); $B/bin/llama-gqz-unpack $W/$tag.gqz $W/$tag.cpp.gguf 4 > $O/cunpack_$tag.log 2>&1; rc=$?
  s=$(sha256sum $W/$tag.cpp.gguf | cut -d' ' -f1); echo "llama-gqz-unpack: exit $rc, $(( $(date +%s) - t0 )) s, $([ "$s" = "$orig" ] && echo EQUAL || echo DIFFERENT ${s:0:16})"; rm -f $W/$tag.cpp.gguf
done
bench() { local name=$1 m=$2 ngl=$3; shift 3
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/mem_$name.txt 2>/dev/null & local MEM=$!
  local t0=$(date +%s.%N); env "$@" $B/bin/llama-bench -m $m -ngl $ngl -fa 1 -p 512 -n 32 -r 3 -o jsonl > $O/bench_$name.jsonl 2> $O/bench_$name.err; local rc=$?
  local wall=$(python3 -c "import time; print(round(time.time() - $t0, 1))"); kill $MEM
  echo "$name: exit $rc, wall $wall s, peak GPU memory $(sort -n $O/mem_$name.txt | tail -1) MiB, $(grep -o '"n_prompt": [0-9]*\|"samples_ts": \[[0-9., ]*\]' $O/bench_$name.jsonl | paste -sd' ')"; }
for r in 1 2 3; do
  for x in moe:$MOE:$NGL_MOE dense:$DENSE:$NGL_DENSE; do IFS=: read tag m ngl <<< "$x"; [[ " $TAGS " == *" $tag "* ]] || continue
    bench ${tag}_gguf_ngl${ngl}_r$r $m $ngl X=0
    bench ${tag}_gqz_ngl${ngl}_r$r $W/$tag.gqz $ngl X=0
    for d in 0 1 2; do n=$((ngl + d)); bench ${tag}_live_ngl${n}_r$r $W/$tag.gqz $n LLAMA_GQZ_LIVE=1; done
  done
done
echo GZ_DONE
} 2>&1 | tee -a $O/run_gz.log
