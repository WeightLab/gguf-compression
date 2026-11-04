#!/bin/bash
# PREDICTIONS S1-S2, S6-S7 (second run; the first, before the page release, is in run1_before_release/) (GQZ2 read by llama.cpp in one pass). Run from the gguf-compression repo root on an idle machine.
# LC = the gqz llama.cpp build, LCSRC = its source tree, T = the C1p text, W = a scratch directory.
set -u
idle() { until [ "$(awk '{print ($1 < 0.5)}' /proc/loadavg)" = 1 ]; do sleep 5; done; echo "  load $(cut -d' ' -f1-3 /proc/loadavg) before: $1"; }
LC=${LC:?}; LCSRC=${LCSRC:?}; T=${T:?}; W=${W:?}; O=results/llamacpp_gqz_stream
one_f1() {  # tag: the 10 containers through llama-gqz-unpack, sha256 against results/model_sha256.txt
  for c in models/packed/{Llama-3.2-1B-Instruct-{Q8_0,Q6_K,Q4_K_M,IQ4_XS},bitnet_b1_58-large-TQ2_0}_B{64,256}.gqz; do
    stem=$(basename $c .gqz); stem=${stem%_B*}
    line=$($LC/bin/llama-gqz-unpack $c $W/out.gguf 4 2>&1)
    got=$(sha256sum $W/out.gguf 2>/dev/null | cut -c1-64); want=$(grep -E "models/$stem.gguf$" results/model_sha256.txt | cut -c1-64)
    echo "$(basename $c) $([ "$got" = "$want" ] && echo IDENTICAL || echo DIFFERENT) $line"
    rm -f $W/out.gguf
  done > $O/$1.txt
}
C=(-f $T -c 512 -b 512 -t 4 --chunks 4 -lv 4)
{ echo "$(date -u +%FT%TZ) commit $(git rev-parse --short HEAD), llama.cpp $(git -C $LCSRC rev-parse --short HEAD) + llamacpp_gqz/gqz_stream.patch, $(nproc) threads, $(lscpu | grep 'Model name' | sed 's/  */ /g')"
  one_f1 s1; echo "S1: $(grep -c IDENTICAL $O/s1.txt) of 10 identical"
  for m in Q8_0 Q6_K Q4_K_M IQ4_XS TQ2_0; do
    stem=Llama-3.2-1B-Instruct-$m; [ $m = TQ2_0 ] && stem=bitnet_b1_58-large-TQ2_0
    g=models/$stem.gguf; z=models/packed/${stem}_B256.gqz
    /usr/bin/time -v $LC/bin/llama-perplexity -m $g "${C[@]}" --kl-divergence-base $W/b_gguf.kld > $O/s2_${m}_gguf.log 2>&1; e1=$?
    /usr/bin/time -v $LC/bin/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/b_gqz.kld > $O/s2_${m}_gqz.log 2>&1; e2=$?
    echo "S2 $m: exits $e1 $e2, logits $(cmp -s $W/b_gguf.kld $W/b_gqz.kld && echo identical || echo DIFFERENT)"
    rm -f $W/b_gguf.kld $W/b_gqz.kld
  done
  for m in Q4_K_M Q8_0; do  # S3, S4: peak RSS of three ways to load, one chunk
    g=models/Llama-3.2-1B-Instruct-$m.gguf; z=models/packed/Llama-3.2-1B-Instruct-${m}_B256.gqz
    C1=(-f $T -c 512 -b 512 -t 4 --chunks 1 -lv 4)
    idle "$m gguf no mmap"; /usr/bin/time -v $LC/bin/llama-perplexity -m $g "${C1[@]}" --load-mode none > $O/s3_${m}_gguf_nommap.log 2>&1
    idle "$m gqz one pass"; /usr/bin/time -v $LC/bin/llama-perplexity -m $z "${C1[@]}" > $O/s3_${m}_gqz_stream.log 2>&1
    idle "$m gqz full"; LLAMA_GQZ_FULL=1 /usr/bin/time -v $LC/bin/llama-perplexity -m $z "${C1[@]}" > $O/s3_${m}_gqz_full.log 2>&1
    for k in gguf_nommap gqz_stream gqz_full; do echo "S3 $m $k: peak RSS $(grep 'Maximum resident' $O/s3_${m}_$k.log | awk '{print $NF}') kB"; done
    grep -h "GQZ2" $O/s3_${m}_gqz_stream.log | sed 's/^[0-9.]* I //'
  done
  echo STREAMDONE
} 2>&1 | tee $O/run_stream.log
