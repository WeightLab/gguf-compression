#!/bin/bash
# Pack, unpack and compare the Q8_0 file at each B (RESULTS.md section 9). Usage: ./run_container.sh [B ...]
# Writes models/packed/ (ignored by git) and results/container/.
set -uo pipefail
src=models/Llama-3.2-1B-Instruct-Q8_0.gguf
mkdir -p models/packed results/container
for B in ${*:-64 256}; do
  gqz=models/packed/Q8_0_B$B.gqz
  back=models/packed/Q8_0_B${B}_restored.gguf
  {
    echo "$(date -u +%FT%TZ), commit $(git log -1 --format=%h)$( { git ls-files --error-unmatch gguf_pack.py >/dev/null 2>&1 && git diff --quiet HEAD -- gguf_pack.py; } || echo ' + uncommitted gguf_pack.py, committed with these results'), $(uname -srm), $(python3 --version), numpy $(python3 -c 'import numpy;print(numpy.__version__)'), CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(free -m | awk '/Mem/{print $2}') MiB RAM"
    echo "cmd: python gguf_pack.py pack $src $gqz --block $B --json results/container/pack_Q8_0_B$B.json"
    /usr/bin/time -f 'pack: %e s wall, %U s user, peak RSS %M KB' python3 gguf_pack.py pack $src $gqz --block $B --json results/container/pack_Q8_0_B$B.json
    echo "cmd: python gguf_pack.py unpack $gqz $back"
    /usr/bin/time -f 'unpack: %e s wall, %U s user, peak RSS %M KB' python3 gguf_pack.py unpack $gqz $back
    sha256sum $src $back
    if cmp $src $back; then echo "cmp: identical"; else echo "cmp: DIFFERENT"; fi
    echo "written bytes: $(stat -c %s $gqz)"
  } 2>&1 | tee results/container/run_B$B.log
  python3 container_compare.py results/container/pack_Q8_0_B$B.json | tee results/container/compare_Q8_0_B$B.txt
done
echo ALLDONE
