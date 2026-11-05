#!/bin/bash
# PREDICTIONS I1-I5. As run_gen.sh. BEST_T, BEST_B are picked from the first part by the script: lowest median of variant 3.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/gen6; mkdir -p $O; cd $W
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
P=$LC/llama-gqz-prof; G="model-bf16.gguf --no-mmap"; I=model-idx8.gguf; K=$SRC/ggml/src/ggml-cuda/idx8-kernels.inc; cp $K k.orig
tok() { grep -m1 '^tokens' $1 | sha256sum | cut -c1-12; }
go() { local l=$1 e=$2; shift 2; local mon=$O/$l.gpu.csv
  nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 100 > $mon 2>&1 & local M=$!
  sleep 0.3; env $e $P "$@" > $O/$l.out 2> $O/$l.err; local rc=$?; kill $M; wait $M 2>/dev/null
  echo "$l: exit $rc, tokens $(tok $O/$l.out), memory.used busy $(awk -F, '$3+0>=50{print $4+0}' $mon | sort -n | awk '{v[NR]=$1}END{print v[int((NR+1)/2)]}'), $(grep -E 'round [0-9]+ gen' $O/$l.out | tail -1 | cut -c1-70)"; }
L="LLAMA_GQZ_LIVE=1 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_VARIANT=3"
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da + gqz_stream.patch, CUDA build; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  gen=(-f C1p.txt -np 32 -n 128 -c 512 -r 3)
  for r in 1 2 3; do
    go gguf_r$r "X=1" -m $G "${gen[@]}"
    for t in 192 256 384 512 768 1024; do for b in 12 24 48 96; do go v3_T${t}_b${b}_r$r "$L LLAMA_IDX8_T=$t LLAMA_IDX8_BLOCKS=$b" -m $I "${gen[@]}"; done; done
    for t in 96 128 192 256; do for b in 24 48 96 192; do go mmv_T${t}_b${b}_r$r "LLAMA_BF16_MMV=1 LLAMA_BF16_T=$t LLAMA_BF16_BLOCKS=$b" -m $G "${gen[@]}"; done; done
  done
  read BEST_T BEST_B < <(python3 - "$O" <<'PY'
import glob, re, statistics as st, sys
best = None
for f in glob.glob(sys.argv[1] + "/v3_T*_b*_r1.out"):
    m = re.search(r"v3_T(\d+)_b(\d+)_r1", f)
    g = []
    for q in glob.glob(f.replace("_r1.out", "_r*.out")):
        for l in open(q, errors="replace"):
            n = re.match(r"round (\d+) gen .*median_token_ms ([\d.]+)", l)
            if n and int(n[1]) > 0: g.append(float(n[2]))
    v = st.median(g)
    if best is None or v < best[0]: best = (v, m[1], m[2])
print(best[1], best[2])
PY
)
  echo "best variant 3: T $BEST_T, blocks $BEST_B"
  B="LLAMA_IDX8_T=$BEST_T LLAMA_IDX8_BLOCKS=$BEST_B"
  for r in 1 2 3; do
    go best_gguf_r$r "X=1" -m $G "${gen[@]}"
    go best_v3_r$r "$L $B" -m $I "${gen[@]}"
    go best_all_r$r "LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_VARIANT=3 $B" -m $I "${gen[@]}"
  done
  # other prompts: later parts of the text
  python3 -c "
t=open('C1p.txt',errors='replace').read()
for i,o in enumerate((5000,15000,30000)): open(f'prompt_o{i}.txt','w').write(t[o:o+400])"
  for i in 0 1 2; do
    go text${i}_gguf "X=1" -m $G -f prompt_o$i.txt -np 0 -n 128 -c 512
    go text${i}_v3 "$L $B" -m $I -f prompt_o$i.txt -np 0 -n 128 -c 512
    go text${i}_all "LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_VARIANT=3 $B" -m $I -f prompt_o$i.txt -np 0 -n 128 -c 512
  done
  a=(-f C1p.txt -c 128 -b 1 -t 4 --chunks 1 -lv 4 -ngl 99)
  env $L $B $LC/llama-perplexity -m $I "${a[@]}" --kl-divergence-base c.kld > $O/kl_base.log 2>&1; echo "base exit $?"
  $LC/llama-perplexity -m model-bf16.gguf "${a[@]}" --load-mode none --kl-divergence-base c.kld --kl-divergence > $O/kl.log 2>&1; echo "KLD against BF16, exit $?: $(grep -A1 'KL Divergence' $O/kl.log | tail -1 | cut -c1-110)"; rm -f c.kld
  # mutants
  while IFS='@' read -r name old new; do
    cp k.orig $K
    OLD="$old" NEW="$new" python3 - "$K" <<'PY'
import os, sys
s = open(sys.argv[1]).read(); o, n = os.environ["OLD"], os.environ["NEW"]
k = s.index("void fused_mmvf_idx8_v3(")
e = s.index("void mmv_bf16(")
assert s[k:e].count(o) == 1, o
open(sys.argv[1], "w").write(s[:k] + s[k:e].replace(o, n) + s[e:])
PY
    prc=$?; if [ $prc != 0 ]; then echo "mutant $name: FAIL, not applied"; continue; fi
    touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof -j4 > b.log 2>&1; rc=$?; [ $rc != 0 ] && { echo "mutant $name: FAIL, build exit $rc"; continue; }
    go mut_$(echo "$name" | tr -c 'a-zA-Z0-9\n' _) "$L $B" -m $I -f C1p.txt -np 32 -n 32 -c 512
  done <<'M'
no mutant@float acc2 = 0.f;@float acc2  = 0.f;
sign flipped@acc  = fmaf(__uint_as_float(w01 << 16), xs.x, acc);@acc  = fmaf(-__uint_as_float(w01 << 16), xs.x, acc);
activations at a wrong offset@const float4 xs = h ? x1 : x0;@const float4 xs = h ? x0 : x1;
carried symbols dropped@*(u32*)row = *(const u32*)(row + 8);@*(u32*)row = 0;
M
  cp k.orig $K; touch $SRC/ggml/src/ggml-cuda/idx8-live.cu; cmake --build $SRC/build-cuda --target llama-gqz-prof llama-perplexity -j4 > b.log 2>&1; rc=$?; echo "restored build exit $rc"
  echo I_DONE
} 2>&1 | tee $O/run_i.log
