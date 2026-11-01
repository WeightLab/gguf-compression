set -uo pipefail
W=~/compression/gguf-models-wide; mkdir -p $W/results/container; cd $W
tar xzf code_wide.tgz
ln -sfn ~/compression/gguf-models/models models; ln -sfn models/packed packed
grep gemma-2-2b-it-Q8_0 ~/compression/gguf-models/model_sha256.txt > model_sha256.txt
PY=~/venv_gpu/bin/python; COMMIT=8540793; stem=gemma-2-2b-it-Q8_0; src=models/$stem.gguf
cond() { echo "$(date -u +%FT%TZ), code from commit $COMMIT, $(uname -srm), $($PY --version), numpy $($PY -c 'import numpy;print(numpy.__version__)'), CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(free -m | awk '/Mem/{print $2}') MiB RAM (WSL2)"; }
for B in 64 256; do
  gqz=models/packed/${stem}_B$B.gqz; back=models/packed/${stem}_B${B}_restored.gguf
  { cond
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
  echo "$stem B=$B $(grep cmp: results/container/run_${stem}_B$B.log)"
done
PY=$PY TAG=gtx1050ti_wide BACKEND=cupy KERNELS=3 COMMIT=$COMMIT STEMS=$stem ./run_gpu_remote.sh > /dev/null 2>&1
echo "GPU identical $(grep -c IDENTICAL results/run_gtx1050ti_wide.log) different $(grep -c DIFFERENT results/run_gtx1050ti_wide.log)"; grep -A2 "^tests" results/run_gtx1050ti_wide.log | tail -1
PY=$PY TAG=gtx1050ti_wide BACKEND=cupy KERNELS=3 R=3 COMMIT=$COMMIT STEMS=$stem ./run_gpu_repeats.sh > /dev/null 2>&1
{ echo "$(date -u +%F) GQZ_BACKEND=cupy $PY mutants_gpu.py (commit $COMMIT), GTX 1050 Ti"; GQZ_BACKEND=cupy $PY mutants_gpu.py; echo "exit $?"; } > results/mutants_gtx1050ti_wide.txt 2>&1
echo "mutants caught $(grep -c caught results/mutants_gtx1050ti_wide.txt) missed $(grep -c MISSED results/mutants_gtx1050ti_wide.txt)"
echo WIDEDONE
