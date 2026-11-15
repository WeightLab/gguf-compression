#!/bin/bash
# LV on the desktop (PREDICTIONS LV), repo 61d1d4e2.
C=~/compression; L=$C/gqz_live; S=$L/v1_src; MW=$C/mixed-precision-quantization/work
TAR=$S/v1.0.0.tar.gz PATCH=$S/llamacpp_gqz/gqz_stream_v1.patch W=$MW/llama.cpp-v1 NX=$MW/llama.cpp-nx/build-cuda \
SHSRC=$S/results/generation/mmvq_shapes/mmvq_shapes.cpp SH_OLD=$L/gen80/mmvq_shapes WC=$L/gen80/wcache \
RT=$S/results/generation/mmvq_rt AT=$S/autotune/autotune.py TXT=$L/C1p.txt BF16=$L/model-bf16.gguf IDX8=$L/model-idx8.gguf \
GQZ=$L/bf16.gqz Q15=$C/gguf-models/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
DENSE=$C/qc14/w/aq_Q4_K_M-C3-tuned.gguf NGL_DENSE=18 MOE=$C/gguf-models/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf NGL_MOE=8 \
O=$L/v1 COMMIT=61d1d4e2 bash $S/results/v1/run_v1.sh
