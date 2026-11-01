# Same-session control (RESULTS section 18): Llama-3.2-1B and Llama-3.1-8B containers (B = 256), kernels v3,
# alternating, 5 rounds, to separate model size from session conditions.
set -uo pipefail
W=~/compression/gguf-models-ctl; mkdir -p $W/packed $W/results; cd $W
for f in gguf_pack.py gguf_read.py gpu_decode.py gpu_kernels.py kquants.py kq_measure.py q8_measure.py; do cp ~/compression/gguf-models/$f .; done
ln -sfn /mnt/f/gqz_ctl/Llama-3.2-1B-Instruct-Q8_0_B256.gqz packed/; ln -sfn /mnt/f/gqz_ctl/Llama-3.2-1B-Instruct-IQ4_XS_B256.gqz packed/
for s in Meta-Llama-3.1-8B-Instruct-Q8_0 Meta-Llama-3.1-8B-Instruct-IQ4_XS; do ln -sfn ~/compression/gguf-models/models/packed/${s}_B256.gqz packed/; done
cp packed/*1B*.gqz /tmp/ 2>/dev/null; for s in Llama-3.2-1B-Instruct-Q8_0 Llama-3.2-1B-Instruct-IQ4_XS; do ln -sfn /tmp/${s}_B256.gqz packed/${s}_B256.gqz; done
grep -h -E "Llama-3.2-1B-Instruct-(Q8_0|IQ4_XS).gguf$" ~/compression/gguf-gpu-v3b/model_sha256.txt | grep -E "^[0-9a-f]{64}  " > model_sha256.txt
grep -h -E "Meta-Llama-3.1-8B-Instruct-(Q8_0|IQ4_XS).gguf$" ~/compression/gguf-models/model_sha256.txt >> model_sha256.txt
PY=~/venv_gpu/bin/python
log=results/run_ctl.log
{ echo "$(date -u +%FT%TZ) control: kernels v3, B = 256, 5 rounds alternating 1B and 8B, code from commit a849355, $($PY --version), cupy $($PY -c 'import cupy;print(cupy.__version__)')"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu --format=csv -l 1 > results/gpu_monitor_ctl.csv 2>&1 &
  MON=$!
  for r in 1 2 3 4 5; do
    for s in Llama-3.2-1B-Instruct-Q8_0 Meta-Llama-3.1-8B-Instruct-Q8_0 Llama-3.2-1B-Instruct-IQ4_XS Meta-Llama-3.1-8B-Instruct-IQ4_XS; do
      want=$(grep -E "models/$s.gguf" model_sha256.txt | cut -c1-64)
      $PY gpu_decode.py packed/${s}_B256.gqz restored.gguf --backend cupy --kernels 3 --json results/ctl_${s}_B256_v3_r$r.json > /dev/null
      got=$(sha256sum restored.gguf | cut -c1-64)
      echo "$(date -u +%T) r$r $s B=256 v3 $([ "$want" = "$got" ] && echo IDENTICAL || echo DIFFERENT)"
    done
  done
  kill $MON; rm -f restored.gguf /tmp/Llama-3.2-1B-Instruct-*_B256.gqz
  echo CTLDONE
} 2>&1 | tee $log | tail -3
