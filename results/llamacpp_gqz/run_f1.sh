#!/bin/bash
# F1 and F3 (PREDICTIONS.md § GQZ2 read by llama.cpp): restore the 10 containers with llama-gqz-unpack (4 threads),
# compare each restored file's sha256 with results/model_sha256.txt. Run from the gguf-compression repo root;
# LC = the gqz llama.cpp build, OUT = a scratch file. Optional: a tag for the output file (mutant runs).
set -u
LC=${LC:?}; OUT=${OUT:?}; TAG=${1:-f1}
for c in models/packed/{Llama-3.2-1B-Instruct-{Q8_0,Q6_K,Q4_K_M,IQ4_XS},bitnet_b1_58-large-TQ2_0}_B{64,256}.gqz; do
  stem=$(basename $c .gqz); stem=${stem%_B*}
  line=$($LC/bin/llama-gqz-unpack $c $OUT 4 2>&1)
  got=$(sha256sum $OUT | cut -c1-64); want=$(grep -E "models/$stem.gguf$" results/model_sha256.txt | cut -c1-64)
  echo "$(basename $c) $([ "$got" = "$want" ] && echo IDENTICAL || echo DIFFERENT) $line"
  rm -f $OUT
done | tee results/llamacpp_gqz/$TAG.txt
