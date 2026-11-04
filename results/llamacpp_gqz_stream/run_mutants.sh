#!/bin/bash
# S5: four mutants of the slice code in src/llama-gqz.cpp, each rebuilt into llama-gqz-unpack and run on the 10
# containers; the source restored after each. Run from the gguf-compression repo root; LCSRC = the gqz worktree.
set -u
LCSRC=${LCSRC:?}; W=${W:?}; S=$LCSRC/src/llama-gqz.cpp; BAK=$W/llama-gqz.cpp.bak; O=results/llamacpp_gqz_stream
cp $S $BAK
m() {  # tag, sed expressions...
  local tag=$1; shift
  cp $BAK $S; sed -i "$@" $S
  if cmp -s $S $BAK; then echo "$tag: sed changed nothing"; return; fi
  cmake --build $LCSRC/build --target llama-gqz-unpack > /dev/null 2>&1 || { echo "$tag: build failed"; return; }
  for c in models/packed/{Llama-3.2-1B-Instruct-{Q8_0,Q6_K,Q4_K_M,IQ4_XS},bitnet_b1_58-large-TQ2_0}_B{64,256}.gqz; do
    stem=$(basename $c .gqz); stem=${stem%_B*}
    line=$($LCSRC/build/bin/llama-gqz-unpack $c $W/out.gguf 4 2>&1 | tail -1)
    got=$(sha256sum $W/out.gguf 2>/dev/null | cut -c1-64); want=$(grep -E "models/$stem.gguf$" results/model_sha256.txt | cut -c1-64)
    echo "$(basename $c) $([ "$got" = "$want" ] && echo IDENTICAL || echo DIFFERENT) $line"; rm -f $W/out.gguf
  done > $O/mutant_$tag.txt
  echo "$tag: $(grep -c IDENTICAL $O/mutant_$tag.txt) identical, $(grep -vc IDENTICAL $O/mutant_$tag.txt) not ($(grep -c FAIL $O/mutant_$tag.txt) with an error)"
}
{
m SM1 -e 's|const uint64_t blk0 = i0 / s.b, blk1|const uint64_t blk0 = i0 / s.b + 1, blk1|'
m SM2 -e 's|const uint64_t k1 = std::min(nblk, k0 + S), m = k1 - k0;|const uint64_t k1 = std::min(nblk, k0 + S - 1), m = k1 - k0;|'
m SM3 -e 's|    if (i0 % s.b) throw std::runtime_error("range not on an index block");||' -e 's|    return std::max<uint64_t>(1, std::min(S, nblk));|    return std::max<uint64_t>(1, std::min(S > 1 ? S - 1 : S, nblk));|'
m SM4 -e 's|memcpy(dst, ix.header.data() + off, hi - off);|memcpy(dst, ix.header.data() + off + 1, hi - off - 1);|'
cp $BAK $S; cmake --build $LCSRC/build --target llama-gqz-unpack > /dev/null 2>&1 && echo "source restored, tool rebuilt"
} 2>&1 | tee $O/mutants.txt
