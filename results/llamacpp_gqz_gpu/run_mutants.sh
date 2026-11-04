#!/bin/bash
# Can G1 fail? Two mutants of the slice upload to the GPU (src/llama-model-loader.cpp), each built, run with the .gqz in
# one pass and compared with the .gguf's logits; the source is restored and rebuilt at the end. Desktop, CUDA build.
set -uo pipefail
SRC=${SRC:?}; W=${W:?}; LC=$SRC/build-cuda; T=$W/C1p.txt; O=$W/results; m=Llama-3.2-1B-Instruct-Q4_K_M
export LD_LIBRARY_PATH=$HOME/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}
F=$SRC/src/llama-model-loader.cpp; cp $F $W/loader.orig
C=(-f $T -c 512 -b 512 -t 4 --chunks 1 -lv 4 -ngl 99)
build() { cmake --build $SRC/build-cuda --target llama-perplexity -j4 > $W/b.log 2>&1; rc=$?; echo "build exit $rc"; }
{ echo "$(date -u +%FT%TZ) llama.cpp $(git -C $SRC rev-parse --short HEAD) + working tree"
  $LC/bin/llama-perplexity -m $W/$m.gguf "${C[@]}" --kl-divergence-base $W/base.kld > $O/mut_base.log 2>&1; rc=$?; echo "baseline .gguf: exit $rc"
  $LC/bin/llama-perplexity -m ~/compression/gguf-gpu/packed/${m}_B256.gqz "${C[@]}" --kl-divergence-base $W/same.kld > $O/mut_none.log 2>&1; rc=$?
  echo "no mutant .gqz: exit $rc, logits $(cmp -s $W/base.kld $W/same.kld && echo identical || echo DIFFERENT)"
  for mut in rel_zero short_by_one; do
    cp $W/loader.orig $F
    case $mut in
      rel_zero) sed -i 's/ggml_backend_tensor_set(cur, p, rel, k);/ggml_backend_tensor_set(cur, p, 0, k);/' $F;;
      short_by_one) sed -i 's/ggml_backend_tensor_set(cur, p, rel, k);/ggml_backend_tensor_set(cur, p, rel, k - 1);/' $F;;
    esac
    cmp -s $F $W/loader.orig && { echo "$mut: FAIL, mutation not applied"; continue; }
    build; rm -f $W/mut.kld
    $LC/bin/llama-perplexity -m ~/compression/gguf-gpu/packed/${m}_B256.gqz "${C[@]}" --kl-divergence-base $W/mut.kld > $O/mut_$mut.log 2>&1; rc=$?
    if cmp -s $W/base.kld $W/mut.kld; then v=SURVIVED; else v=CAUGHT; fi
    echo "$mut: exit $rc, logits $v, $(grep -o 'Final estimate: PPL = [0-9.a-z]*' $O/mut_$mut.log)"
  done
  cp $W/loader.orig $F; build
  $LC/bin/llama-perplexity -m ~/compression/gguf-gpu/packed/${m}_B256.gqz "${C[@]}" --kl-divergence-base $W/same.kld > $O/mut_restored.log 2>&1; rc=$?
  echo "restored .gqz: exit $rc, logits $(cmp -s $W/base.kld $W/same.kld && echo identical || echo DIFFERENT)"
  rm -f $W/*.kld; echo MUTDONE
} 2>&1 | tee $O/mutants.txt
