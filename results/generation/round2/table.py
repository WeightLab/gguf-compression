#!/usr/bin/env python3
"""Medians of round 2 (E1-E6): generated ms per token (rounds 2-3 of each process), prompt ms (passes 2-4)."""
import glob, re, statistics as st
def get(pat):
    p, g = [], []
    for f in sorted(glob.glob(pat)):
        k = 0
        for l in open(f, errors="replace"):
            m = re.match(r"round (\d+) prompt_ms ([\d.]+)", l)
            if m and int(m[1]) > 0: p.append(float(m[2]))
            m = re.match(r"round (\d+) gen n=(\d+) total_ms ([\d.]+) median_token_ms ([\d.]+)", l)
            if m and int(m[1]) > 0: g.append(float(m[4]))
    return p, g
for lab in "E2_gguf E2_gguf_nofuse E2_fused E2_fused_nofuse E4_fusedT64 E4_fusedT128 E4_fusedT192 E4_fusedT256 E4_slotT128 E4_slotT256 E4_slotT512 E5_fused2".split():
    _, g = get(lab + "_r*.out")
    print(f"{lab}: gen ms per token median {st.median(g):.2f} ({min(g):.2f}-{max(g):.2f}), n={len(g)}" if g else f"{lab}: none")
for lab in "E3_gguf_auto E3_gguf_f32 E3_gguf_bf16 E3_slot_auto E3_slot_f32 E3_slot_bf16 E6_gguf_ub512 E6_gguf_ub1024 E6_gguf_ub2048".split():
    p, _ = get(lab + "_r*.out")
    print(f"{lab}: prompt ms median {st.median(p):.1f} ({min(p):.1f}-{max(p):.1f}), n={len(p)}" if p else f"{lab}: none")
