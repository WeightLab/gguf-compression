#!/bin/bash
# PREDICTIONS TT1-TT4, TT6: section 6's measurement on the new ternary files (models/ternary2/, results/ternary2/sources.txt).
set -u
O=results/ternary2; M=models/ternary2
{ echo "$(date -u +%FT%TZ) commit $(git rev-parse --short HEAD), $(python3 --version), numpy $(python3 -c 'import numpy;print(numpy.__version__)')"
  for g in bitnet-2b4t-tq2_0 llama3-8b-1.58-tq2_0; do
    python3 kq_measure.py $M/$g.gguf --out $O/kq_measure_$g.json > $O/kq_measure_$g.log 2>&1; echo "$(date -u +%T) $g exit $?"
  done
  for s in falcon-e-1b-base falcon3-1b-instruct-1.58bit; do
    python3 ternary_safetensors.py $M/$s.safetensors --out $O/kq_measure_$s.json > $O/kq_measure_$s.log 2>&1; echo "$(date -u +%T) $s exit $?"
  done
  echo MEASUREDONE; } 2>&1 | tee $O/run_measure.log
