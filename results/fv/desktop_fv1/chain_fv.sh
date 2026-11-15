#!/bin/bash
C=~/compression; MW=$C/mixed-precision-quantization/work; S=$C/gqz_live/fv_src
B=$MW/llama.cpp-nx/build-cuda/bin AT=$S/autotune/autotune.py TXT=$C/gqz_live/C1p.txt MOE=$C/gguf-models/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf NGL_MOE=8 DENSE=$C/qc14/w/aq_Q4_K_M-C3-tuned.gguf NGL_DENSE=18 EQ=$C/qc14/w/aq_eqtime.gguf O=$C/gqz_live/fv1 COMMIT=e134c48f bash $S/results/fv/run_fv.sh
