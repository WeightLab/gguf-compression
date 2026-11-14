#!/bin/bash
# NX on the desktop (PREDICTIONS NX), repo e2fa18ad.
C=~/compression; L=$C/gqz_live; S=$L/nx_src; MW=$C/mixed-precision-quantization/work
STOCK=$MW/llama.cpp PATCH=$S/llamacpp_gqz/gqz_stream.patch NX=$MW/llama.cpp-nx OLD=$MW/llama.cpp-gqz-cuda/build-cuda \
SH=$L/gen80/mmvq_shapes WC=$L/gen80/wcache RT=$S/results/generation/mmvq_rt AT=$S/autotune/autotune.py TXT=$L/C1p.txt \
DENSE=$C/qc14/w/aq_Q4_K_M-C3-tuned.gguf NGL_DENSE=18 MOE=$C/gguf-models/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf NGL_MOE=8 \
O=$L/nx1 COMMIT=e2fa18ad bash $S/results/nx/run_nx.sh
