#!/bin/bash
# F2 (PREDICTIONS.md § GQZ2 read by llama.cpp): logits of the .gguf and of its .gqz (B = 256) through the patched
# llama-perplexity, same binary, threads and text (C1p of mixed-precision-quantization, first 4 chunks of 512); the
# logit files compared with cmp, then the KLD of the .gqz run against the .gguf base. Run from the repo root.
set -u
LC=${LC:?}; T=${T:?}; W=${W:?}; O=results/llamacpp_gqz
C=(-f $T -c 512 -b 512 -t 4 --chunks 4 -lv 4)
for m in Q4_K_M Q8_0; do
  g=models/Llama-3.2-1B-Instruct-$m.gguf; z=models/packed/Llama-3.2-1B-Instruct-${m}_B256.gqz
  /usr/bin/time -v $LC/bin/llama-perplexity -m $g "${C[@]}" --kl-divergence-base $W/base_${m}_gguf.kld > $O/f2_${m}_gguf.log 2>&1; echo "$m gguf exit $?"
  /usr/bin/time -v $LC/bin/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/base_${m}_gqz.kld > $O/f2_${m}_gqz.log 2>&1; echo "$m gqz exit $?"
  cmp -s $W/base_${m}_gguf.kld $W/base_${m}_gqz.kld && echo "$m logits identical" || echo "$m logits DIFFERENT"
  $LC/bin/llama-perplexity -m $z "${C[@]}" --kl-divergence-base $W/base_${m}_gguf.kld --kl-divergence > $O/f2_${m}_kld.log 2>&1; echo "$m kld exit $?"
  grep -E "Mean    KLD|Same top p" $O/f2_${m}_kld.log
  rm -f $W/base_${m}_gguf.kld $W/base_${m}_gqz.kld
done
