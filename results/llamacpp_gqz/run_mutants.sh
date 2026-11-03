#!/bin/bash
# F4: four mutants of src/llama-gqz.cpp, each rebuilt into llama-gqz-unpack and run on the 10 containers (run_f1.sh);
# the source is restored after each. Run from the gguf-compression repo root; LCSRC = the gqz llama.cpp worktree.
set -u
LCSRC=${LCSRC:?}; OUT=${OUT:?}; S=$LCSRC/src/llama-gqz.cpp; BAK=$OUT.src.bak
cp $S $BAK
m() {  # tag, sed expression
  cp $BAK $S; sed -i "$2" $S
  if cmp -s $S $BAK; then echo "$1: sed changed nothing"; return; fi
  cmake --build $LCSRC/build --target llama-gqz-unpack > /dev/null 2>&1 || { echo "$1: build failed"; return; }
  LC=$LCSRC/build OUT=$OUT bash results/llamacpp_gqz/run_f1.sh mutant_$1 > /dev/null
  echo "$1: $(grep -c IDENTICAL results/llamacpp_gqz/mutant_$1.txt) identical, $(grep -vc IDENTICAL results/llamacpp_gqz/mutant_$1.txt) not: $(grep -v IDENTICAL results/llamacpp_gqz/mutant_$1.txt | cut -d' ' -f1 | tr '\n' ' ')"
}
# FM1 canonical order: symbols of one length in descending order
m FM1 's|for (size_t s = 0; s < lengths.size(); s++) if ((int) lengths\[s\] == l)|for (size_t s = lengths.size(); s-- > 0;) if ((int) lengths[s] == l)|'
# FM2 every block of a superblock starts at the superblock offset
m FM2 's|            p += lens\[i\];|            (void) 0;|'
# FM3 Q4_K/Q5_K: the high bits of scales and mins swapped in the 12-byte packing
m FM3 's|o\[8 + j\] = (sc\[4 + j\] \& 0xF) \| ((mn\[4 + j\] \& 0xF) << 4);|o[8 + j] = (mn[4 + j] \& 0xF) \| ((sc[4 + j] \& 0xF) << 4);|'
# FM4 TQ2_0: trits read highest first
m FM4 's|for (uint64_t j = 0; j < i % GROUP; j++) v /= 3;|for (uint64_t j = 0; j < GROUP - 1 - i % GROUP; j++) v /= 3;|'
cp $BAK $S; rm -f $BAK; cmake --build $LCSRC/build --target llama-gqz-unpack > /dev/null 2>&1 && echo "source restored, tool rebuilt"
