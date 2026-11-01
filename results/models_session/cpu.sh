# CPU phase for the other-models session (PREDICTIONS M1-M4): one lane per argument list, run in parallel.
set -uo pipefail
W=~/compression/gguf-models; cd $W
export PATH=$W/bin:$PATH
PY=~/venv_gpu/bin/python
COMMIT=a849355
cond() { echo "$(date -u +%FT%TZ), code from commit $COMMIT, $(uname -srm), $($PY --version), numpy $($PY -c 'import numpy;print(numpy.__version__)'), zstandard $($PY -c 'import zstandard;print(zstandard.__version__)'), $(zstd --version | cut -d, -f1), CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(free -m | awk '/Mem/{print $2}') MiB RAM (WSL2)"; }
one() {
  stem=$1; read oid size repo rev name < <(grep " $stem.gguf$" hf_lfs.txt)
  src=models/$stem.gguf
  echo "$(date -u +%T) $stem download" >> results/progress.log
  curl -sSL --fail --retry 5 -o $src "https://huggingface.co/$repo/resolve/$rev/$stem.gguf" || { echo "$stem DOWNLOAD FAILED" >> results/progress.log; return; }
  sha=$(sha256sum $src | cut -c1-64)
  echo "$sha  models/$stem.gguf" >> model_sha256.txt
  echo "$repo@$rev $stem.gguf, downloaded $(date -u +%F), $(stat -c %s $src) bytes; SHA-256 $([ $sha = $oid ] && echo equal || echo DIFFERENT) to the Hugging Face LFS record" >> results/model_sources.txt
  { cond; echo "cmd: zstd -3 -T0 -c $src | wc -c"; /usr/bin/time -f '%e s wall, peak RSS %M KB' bash -c "zstd -3 -T0 -c $src | wc -c"; } > results/zstd_whole/$stem.txt 2>&1
  for B in 64 256; do
    gqz=models/packed/${stem}_B$B.gqz; back=models/packed/${stem}_B${B}_restored.gguf
    {
      cond
      echo "cmd: python gguf_pack.py pack $src $gqz --block $B --json results/container/pack_${stem}_B$B.json"
      /usr/bin/time -f 'pack: %e s wall, %U s user, peak RSS %M KB' $PY gguf_pack.py pack $src $gqz --block $B --json results/container/pack_${stem}_B$B.json
      echo "cmd: python gguf_pack.py unpack $gqz $back"
      /usr/bin/time -f 'unpack: %e s wall, %U s user, peak RSS %M KB' $PY gguf_pack.py unpack $gqz $back
      sha256sum $src $back
      if cmp $src $back; then echo "cmp: identical"; else echo "cmp: DIFFERENT"; fi
      echo "written bytes: $(stat -c %s $gqz)"
    } > results/container/run_${stem}_B$B.log 2>&1
    rm -f $back
    $PY container_compare.py results/container/pack_${stem}_B$B.json > results/container/compare_${stem}_B$B.txt 2>&1
    echo "$(date -u +%T) $stem B=$B $(grep cmp: results/container/run_${stem}_B$B.log)" >> results/progress.log
  done
  { cond; echo "cmd: python zstd_fields.py $src --levels 3"; /usr/bin/time -f '%e s wall, peak RSS %M KB (python only)' $PY zstd_fields.py $src --levels 3 --out results/zstd_fields/$stem.json | tail -n +1 | grep -E '^-3|wall'; } > results/zstd_fields/run_$stem.log 2>&1
  echo "$(date -u +%T) $stem zstd_fields done" >> results/progress.log
}
lane() { for s in "$@"; do one $s; done; }
lane Qwen2.5-1.5B-Instruct-Q8_0 Qwen2.5-1.5B-Instruct-Q6_K Qwen2.5-1.5B-Instruct-Q4_K_M Qwen2.5-1.5B-Instruct-IQ4_XS gemma-2-2b-it-Q8_0 gemma-2-2b-it-Q6_K gemma-2-2b-it-Q4_K_M gemma-2-2b-it-IQ4_XS &
lane Meta-Llama-3.1-8B-Instruct-Q8_0 Meta-Llama-3.1-8B-Instruct-Q6_K &
lane Meta-Llama-3.1-8B-Instruct-IQ4_XS Meta-Llama-3.1-8B-Instruct-Q4_K_M &
wait
echo "$(date -u +%T) CPUDONE" >> results/progress.log
# GPU phase (M5, M6): kernels v3, a timing and a --check-cpu pass per container, then 3 timing rounds
ln -sfn models/packed packed
STEMS="$(grep -o 'models/[^ ]*\.gguf' model_sha256.txt | sed 's#models/##;s#\.gguf##' | sort | tr '\n' ' ')"
PY=$PY TAG=gtx1050ti_models BACKEND=cupy KERNELS=3 COMMIT=$COMMIT STEMS="$STEMS" ./run_gpu_remote.sh > /dev/null 2>&1
echo "$(date -u +%T) GPU identical $(grep -c IDENTICAL results/run_gtx1050ti_models.log) different $(grep -c DIFFERENT results/run_gtx1050ti_models.log)" >> results/progress.log
PY=$PY TAG=gtx1050ti_models BACKEND=cupy KERNELS=3 R=3 COMMIT=$COMMIT STEMS="$STEMS" ./run_gpu_repeats.sh > /dev/null 2>&1
echo "$(date -u +%T) ALLDONE" >> results/progress.log
