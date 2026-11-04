#!/bin/bash
# PREDICTIONS RC1-RC3 (ternary_rowclass.py on the five models) and TT5 (containers of the two new TQ2_0 GGUF files,
# B = 64 and 256, run_container.sh; zstd -3 and -19 of the whole files). Run from the repo root.
set -u
O=results/ternary2
{ echo "$(date -u +%FT%TZ) commit $(git rev-parse --short HEAD), $(python3 --version), zstd $(zstd -V | grep -o 'v[0-9.]*')"
  for m in models/bitnet_b1_58-large-TQ2_0.gguf models/ternary2/bitnet-2b4t-tq2_0.gguf models/ternary2/falcon-e-1b-base.safetensors models/ternary2/falcon3-1b-instruct-1.58bit.safetensors models/ternary2/llama3-8b-1.58-tq2_0.gguf; do
    n=$(basename $m); n=${n%.*}
    python3 ternary_rowclass.py $m --out $O/rowclass_$n.json > $O/rowclass_$n.log 2>&1; rc=$?; echo "$(date -u +%T) rowclass $n exit $rc"
  done
  for s in bitnet-2b4t-tq2_0 llama3-8b-1.58-tq2_0; do
    ./run_container.sh $s 64 256 > $O/container_$s.out 2>&1; rc=$?; echo "$(date -u +%T) container $s exit $rc: $(grep -h 'cmp:' results/container/run_${s}_B*.log | tr '\n' ' ')"
    for l in 3 19; do b=$(zstd -$l -T0 -c models/$s.gguf | wc -c); echo "zstd -$l $s $b bytes of $(stat -L -c %s models/$s.gguf)"; done
  done
  echo CONTDONE; } 2>&1 | tee $O/run_containers.log
