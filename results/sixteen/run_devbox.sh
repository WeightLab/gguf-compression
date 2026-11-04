#!/bin/bash
# PREDICTIONS F1-F7 (F16 and BF16 in the container). Dev box. Run from the repo root.
# PY = python with numpy, SRC = the gqz llama.cpp tree, BF = model-bf16.gguf, T = the C1p text, W = a scratch directory.
set -u
PY=${PY:?}; SRC=${SRC:?}; BF=${BF:?}; T=${T:?}; W=${W:?}; O=results/sixteen; LC=$SRC/build/bin; mkdir -p $W models/packed
ulimit -v 6500000
TQ=models/ternary2/bitnet-2b4t-tq2_0.gguf
{ echo "$(date -u +%FT%TZ) commit $(git rev-parse --short HEAD), llama.cpp $(git -C $SRC rev-parse --short HEAD) + llamacpp_gqz/gqz_stream.patch, $(lscpu | grep 'Model name' | sed 's/  */ /g'), $($PY --version), zstd $(zstd -V | grep -o 'v[0-9.]*'), ulimit -v 6500000 kB"
  for g in $TQ $BF; do
    s=$(basename $g .gguf); want=$(sha256sum $g | cut -c1-64); echo "$s: $(stat -c %s $g) B, sha256 $want"
    for B in 256 64; do
      z=models/packed/16_${s}_B$B.gqz
      /usr/bin/time -f "$s B=$B pack: %e s wall, peak RSS %M kB" $PY gguf_pack.py pack $g $z --block $B --json $O/pack_${s}_B$B.json > $O/pack_${s}_B$B.out 2>&1; rc=$?
      tail -1 $O/pack_${s}_B$B.out; echo "$s B=$B pack exit $rc, $(stat -c %s $z) B, $(awk "BEGIN{printf \"%.4f\", 100*$(stat -c %s $z)/$(stat -c %s $g)}")% of the file"
      /usr/bin/time -f "$s B=$B python unpack: %e s wall, peak RSS %M kB" $PY gguf_pack.py unpack $z $W/py.gguf 2>&1 | tail -1; got=$(sha256sum $W/py.gguf | cut -c1-64); rm -f $W/py.gguf
      echo "$s B=$B python unpack: $([ "$got" = "$want" ] && echo IDENTICAL || echo "DIFFERENT $got")"
      for r in 1 2 3; do
        line=$($LC/llama-gqz-unpack $z $W/c.gguf 4 2>&1); rc=$?; got=$(sha256sum $W/c.gguf | cut -c1-64); rm -f $W/c.gguf
        echo "$s B=$B llama-gqz-unpack round $r: exit $rc, $([ "$got" = "$want" ] && echo IDENTICAL || echo "DIFFERENT $got"), $line"
      done
    done
  done
  echo "$(basename $BF) zstd -3: $(zstd -3 -T1 -c $BF | wc -c) B of $(stat -c %s $BF)"
  C=(-f $T -c 512 -b 512 -t 4 --chunks 1 -lv 4)
  for g in $TQ $BF; do
    s=$(basename $g .gguf); z=models/packed/16_${s}_B256.gqz
    /usr/bin/time -v $LC/llama-perplexity -m $g "${C[@]}" --load-mode none --kl-divergence-base $W/a.kld > $O/logits_${s}_gguf.log 2>&1; e1=$?
    /usr/bin/time -v $LC/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/b.kld > $O/logits_${s}_gqz.log 2>&1; e2=$?
    echo "$s logits: exits $e1 $e2, $(cmp -s $W/a.kld $W/b.kld && echo identical || echo DIFFERENT), $(stat -c %s $W/a.kld) B; peak RSS gguf $(grep 'Maximum resident' $O/logits_${s}_gguf.log | awk '{print $NF}') kB, gqz $(grep 'Maximum resident' $O/logits_${s}_gqz.log | awk '{print $NF}') kB; $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $O/logits_${s}_gqz.log)"
    grep -h GQZ2 $O/logits_${s}_gqz.log | sed 's/^[0-9.]* I //'
    rm -f $W/a.kld $W/b.kld
  done
  echo DEVBOXDONE
} 2>&1 | tee $O/run_devbox.log
