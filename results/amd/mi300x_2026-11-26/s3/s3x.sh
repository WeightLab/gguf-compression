#!/bin/bash
# After AMA (s3 session): AM6 again (idx8_gguf.py needs the tree's gguf-py on PYTHONPATH; s3 attempt 3 stopped on it) and
# the ballot mutant done in place (s3 attempt 3 copied the tree with cp -a, whose build dir still compiled the original
# sources, so its "mutant" was the unmutated code).
G=/root/g; O=$G/out_am6; mkdir -p $O; LOG=$O/am6.log; PY=/root/x/venv/bin/python
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
while tmux has-session -t =s3 2>/dev/null; do sleep 20; done
P=$G/w/v1-gqz; BS=$G/w/v1-stock/build-hip/bin; BP=$P/build-hip/bin; IN=$G/in; TXT=$IN/C1p.txt; W=$G/w
checks() { grep -E '(IDX8|X3_DECODE|X3_COLS)_CHECK ' $O/$1.err | awk -F' wrong' '{n=split($1,a," "); w+=a[n]; c++} END {print c+0 " checks, " w+0 " wrong"}'; }
kld() { grep -E 'Mean +KLD|Same top' $O/$1.out | tr -s ' ' | paste -sd' '; }
bench() { local name=$1 bin=$2 m=$3; shift 3; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $bin/llama-bench -m $m -r 3 -o jsonl -p 512 -n 128 -fa 1 -ngl 99 "$@" > $O/b_$name.jsonl 2> $O/b_$name.err; local rc=$?
  log "$name: exit $rc, $(grep -o '"n_prompt": [0-9]*\|"n_gen": [0-9]*\|"avg_ts": [0-9.]*' $O/b_$name.jsonl | paste -sd' ')"; }
log "== mutant in place"
F=$P/ggml/src/ggml-cuda/idx8-kernels.inc; cp $F $O/idx8-kernels.inc.orig
sed -i 's/#define BALLOT32(p) ((unsigned)((unsigned long long)__ballot(p) >> (warpSize == 64 ? (threadIdx.x \& 32) : 0)))/#define BALLOT32(p) ((unsigned)__ballot(p))/' $F
if cmp -s $F $O/idx8-kernels.inc.orig; then log "mutant NOT applied"; else
  cmake --build $P/build-hip --target llama-gqz-prof -j20 > $O/build_mutant.log 2>&1; log "mutant build: exit $?"
  LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $IN/model-idx8.gguf -f $TXT -np 8 -n 1 -ngl 99 > $O/mutant_check.out 2> $O/mutant_check.err
  log "MUTANT check (fused): $(checks mutant_check); X3 lines with wrong > 0: $(grep -E 'X3_(DECODE|COLS)_CHECK' $O/mutant_check.err | grep -v ' 0 wrong' | wc -l)"
fi
cp $O/idx8-kernels.inc.orig $F; cmake --build $P/build-hip --target llama-bench llama-perplexity llama-gqz-prof -j20 > $O/build_restore.log 2>&1; log "restored build: exit $?"
LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $IN/model-idx8.gguf -f $TXT -np 8 -n 1 -ngl 99 > $O/restored_check.out 2> $O/restored_check.err
log "restored check (fused): $(checks restored_check)"
log "== AM6 Qwen3-8B"
B8=$W/qwen3-8b-bf16.gguf; I8=$W/qwen3-8b-idx8.gguf; PPL=(-f $TXT -c 512 --chunks 8 -fa 1)
[ -f $B8 ] || { PYTHONPATH=$P/gguf-py $PY $P/convert_hf_to_gguf.py /root/w/src8 --outtype bf16 --outfile $B8 > $O/convert8.log 2>&1; log "convert: exit $?"; }
(cd $G/repo && PYTHONPATH=$P/gguf-py $PY idx8_gguf.py --stages export compress pack --src $B8 --work $W/i8work --out $I8 --df11pack $G/repo/bin/df11pack > $O/idx8_gguf8.log 2>&1)
log "idx8_gguf.py: exit $?, $(stat -c %s $B8) -> $(stat -c %s $I8 2>/dev/null) bytes"; rm -rf $W/i8work
if [ -f $I8 ]; then
  LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 LLAMA_IDX8_CHECK=1 $BP/llama-gqz-prof -m $I8 -f $TXT -np 8 -n 1 -ngl 99 > $O/check8.out 2> $O/check8.err
  log "Qwen3-8B LLAMA_IDX8_CHECK fused: $(checks check8)"
  $BP/llama-perplexity -m $B8 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu8.kld > $O/kld8_base.out 2> $O/kld8_base.err; log "kld8 base: exit $?"
  LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 $BP/llama-perplexity -m $I8 "${PPL[@]}" -ngl 99 --kl-divergence-base $W/gpu8.kld --kl-divergence > $O/kld8_fused.out 2> $O/kld8_fused.err
  log "Qwen3-8B idx8 fused against BF16: $(kld kld8_fused)"
  for r in 1 2 3; do
    bench q8b_bf16_stock_r$r $BS $B8 X=0 --
    bench q8b_bf16_patched_r$r $BP $B8 X=0 --
    bench q8b_idx8_live2_r$r $BP $I8 LLAMA_GQZ_LIVE=2 --
    bench q8b_idx8_fused_r$r $BP $I8 LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1 --
  done
fi
log "S3X_DONE"
