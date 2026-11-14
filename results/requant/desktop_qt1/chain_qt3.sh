#!/bin/bash
# QT, eqtime: the code tests again at -ngl 17. The run with autotune's -ngl 18 (ce_eqtime) aborted on 2026-11-14 at
# the first HumanEval request: CUDA out of memory growing the mmq pool in llama-server (-c 4096), after the Flask
# perplexity and the six prompts had passed. autotune measures with llama-bench, which does not hold the server's
# buffers. Same run_ce.sh, the autotune dir copied with -ngl 17 (17/0 measured 4.79 t/s against 18/0's 4.44).
L=~/compression/gqz_live; S=$L/qt_src; W=~/compression/qc14/w; B=~/compression/mixed-precision-quantization/work/llama.cpp-gqz-cuda/build-cuda
O=$L/qt1; A=$O/at_eqtime_ngl17; mkdir -p $A; sed 's/-ngl 18/-ngl 17/' $O/at_eqtime/best_plain.env > $A/best_plain.env
{ echo "$(date -u +%FT%TZ) eqtime code tests again at -ngl 17 (ce_eqtime aborted: CUDA OOM in llama-server at -ngl 18)"
  B=$B M=$W/aq_eqtime.gguf AT_DIR=$A CE=$S/results/code_eval/code_eval.py W=$L/ce_inputs O=$O/ce_eqtime_ngl17 TAG=eqtime_ngl17 \
    COMMIT=d218a923 BASE_KLD=$L/ce_inputs/base_dense_q4km.kld KLD=1 bash $S/results/code_eval/run_ce.sh > /dev/null 2>&1; rc=$?
  echo "code tests eqtime -ngl 17: exit $rc"; grep -E "perplexity|humaneval|prompts|settings|server" $O/ce_eqtime_ngl17/run_ce.log | cut -c1-300
  echo QT3_DONE; } 2>&1 | tee -a $O/run_qt.log
