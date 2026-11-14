#!/bin/bash
# Resume of QT after the desktop went down on 2026-11-13 (~22:37 UTC) during the tuned file's HumanEval: the last
# partial line of samples.jsonl was dropped (copy kept as samples.partial_2026-11-14.jsonl); the remaining problems
# run with the same server settings as run_ce.sh; then the eqtime file through run_qt.sh as planned.
L=~/compression/gqz_live; S=$L/qt_src; W=~/compression/qc14/w; B=~/compression/mixed-precision-quantization/work/llama.cpp-gqz-cuda/build-cuda
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
O=$L/qt1/ce_tuned
{ echo "$(date -u +%FT%TZ) resumed (desktop down from ~22:37 UTC; $(wc -l < $O/humaneval/samples.jsonl) problems kept)"
  $B/bin/llama-server -m $W/aq_Q4_K_M-C3-tuned.gguf -ngl 18 -fa on -c 4096 -np 1 --host 127.0.0.1 --port 8090 > $O/server_resume.out 2> $O/server_resume.err & SRV=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8090/health > /dev/null && break; sleep 5; done
  echo "server: $(curl -s http://127.0.0.1:8090/health)"
  t0=$(date +%s); python3 $S/results/code_eval/code_eval.py humaneval --server http://127.0.0.1:8090 --data $L/ce_inputs/HumanEval.jsonl.gz --out $O/humaneval >> $O/humaneval.log 2>&1; rc=$?
  echo "humaneval: exit $rc, $(( $(date +%s) - t0 )) s, $(tail -1 $O/humaneval.log)"
  kill $SRV; wait $SRV 2>/dev/null; echo CE_DONE; } 2>&1 | tee -a $O/run_ce.log
B=$B AT=$S/autotune/autotune.py TXT=$L/C1p.txt RUN_CE=$S/results/code_eval/run_ce.sh CE=$S/results/code_eval/code_eval.py W=$L/ce_inputs \
  BASE_KLD=$L/ce_inputs/base_dense_q4km.kld O=$L/qt1 COMMIT=d218a923 bash $S/results/requant/run_qt.sh eqtime=$W/aq_eqtime.gguf
