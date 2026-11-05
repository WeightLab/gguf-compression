#!/usr/bin/env python3
"""Medians of round 3 (F1-F5): generated ms per token (rounds 2-3 of each process), prompt ms (passes 2-4), memory.used from run_f.log."""

import glob
import re
import statistics as st
from pathlib import Path

L = Path("run_f.log").read_text(errors="replace").splitlines()
mem = {}
tok = {}
for l in L:
    m = re.match(
        r"(\w+)_r\d: exit (\d+), tokens (\w+), memory.used peak (\d+), busy (\d+)", l
    )
    if m:
        mem.setdefault(m[1], []).append((int(m[4]), int(m[5]), int(m[2])))
        tok.setdefault(m[1], set()).add(m[3])


def get(lab):
    p, g = [], []
    for f in sorted(glob.glob(lab + "_r*.out")):
        for l in Path(f).read_text(errors="replace").splitlines():
            m = re.match(r"round (\d+) prompt_ms ([\d.]+)", l)
            if m and int(m[1]) > 0:
                p.append(float(m[2]))
            m = re.match(
                r"round (\d+) gen n=(\d+) total_ms ([\d.]+) median_token_ms ([\d.]+)", l
            )
            if m and int(m[1]) > 0:
                g.append(float(m[4]))
    return p, g


base = st.median(get("gguf")[1])
for lab, v in mem.items():
    p, g = get(lab)
    gs = (
        f"gen {st.median(g):.2f} ms ({min(g):.2f}-{max(g):.2f}) / gguf {st.median(g) / base:.3f}"
        if g
        else ""
    )
    ps = (
        f"prompt {st.median(p):.1f} ms ({min(p):.1f}-{max(p):.1f})"
        if lab.startswith("p_")
        else ""
    )
    print(
        f"{lab}: {gs}{ps}; memory peak {max(x[0] for x in v)}, busy {st.median(x[1] for x in v):.0f}; exits {sorted({x[2] for x in v})}; token hashes {sorted(tok[lab])}"
    )
