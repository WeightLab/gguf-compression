#!/bin/bash
# Pack, unpack and compare each GGUF file at each B (RESULTS.md sections 9-10).
# Usage: ./run_container.sh FILE_STEM [B ...]   e.g. ./run_container.sh Llama-3.2-1B-Instruct-Q6_K 64 256
# Writes models/packed/ (ignored by git) and results/container/.
set -uo pipefail
stem=$1; shift
src=models/$stem.gguf
mkdir -p models/packed results/container
for B in ${*:-64 256}; do
  gqz=models/packed/${stem}_B$B.gqz
  back=models/packed/${stem}_B${B}_restored.gguf
  {
    echo "$(date -u +%FT%TZ), commit $(git log -1 --format=%h)$( { git ls-files --error-unmatch gguf_pack.py >/dev/null 2>&1 && git diff --quiet HEAD -- gguf_pack.py kquants.py; } || echo ' + uncommitted gguf_pack.py, committed with these results'), $(uname -srm), $(python3 --version), numpy $(python3 -c 'import numpy;print(numpy.__version__)'), CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(free -m | awk '/Mem/{print $2}') MiB RAM"
    echo "cmd: python gguf_pack.py pack $src $gqz --block $B --json results/container/pack_${stem}_B$B.json"
    /usr/bin/time -f 'pack: %e s wall, %U s user, peak RSS %M KB' python3 gguf_pack.py pack $src $gqz --block $B --json results/container/pack_${stem}_B$B.json
    echo "cmd: python gguf_pack.py unpack $gqz $back"
    /usr/bin/time -f 'unpack: %e s wall, %U s user, peak RSS %M KB' python3 gguf_pack.py unpack $gqz $back
    sha256sum $src $back
    if cmp $src $back; then echo "cmp: identical"; else echo "cmp: DIFFERENT"; fi
    echo "written bytes: $(stat -c %s $gqz)"
  } 2>&1 | tee results/container/run_${stem}_B$B.log
  python3 container_compare.py results/container/pack_${stem}_B$B.json | tee results/container/compare_${stem}_B$B.txt
done
echo ALLDONE
