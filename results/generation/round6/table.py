#!/usr/bin/env python3
"""Medians of round 6 (I1-I5): generated ms per token, rounds 2-3 of each process; tokens against the .gguf's on the same prompt; memory from run_i.log."""

import glob
import re
import statistics as st
from pathlib import Path


def row(lab):
    g, h = [], set()
    tok = None
    for f in sorted(glob.glob(lab + ".out") + glob.glob(lab + "_r*.out")):
        for l in Path(f).read_text(errors="replace").splitlines():
            m = re.match(
                r"round (\d+) gen n=(\d+) total_ms ([\d.]+) median_token_ms ([\d.]+).*hash (\w+)",
                l,
            )
            if m:
                h.add(m[5])
                if int(m[1]) > 0 or lab.startswith("text"):
                    g.append(float(m[4]))
            if l.startswith("tokens"):
                tok = l.split()[1:]
    return g, h, tok


mem = {}
for l in Path("run_i.log").read_text(errors="replace").splitlines():
    m = re.match(r"(\w+?)(_r\d)?: exit \d+, tokens \w+, memory.used busy (\d+)", l)
    if m:
        mem.setdefault(m[1], []).append(int(m[3]))
b, _, rt = row("gguf")
base = st.median(b)
labs = sorted({re.sub(r"_r\d\.out$", "", f) for f in glob.glob("*_r1.out")})
for lab in ["gguf"] + [
    x for x in labs if x not in ("gguf",) and not x.startswith("mut")
]:
    g, h, t = row(lab)
    print(
        f"{lab}: {st.median(g):.2f} ms ({min(g):.2f}-{max(g):.2f}), / gguf {st.median(g) / base:.3f}, tokens equal {sum(a == b for a, b in zip(t, rt))}/128, hashes {len(h)}, memory while busy {st.median(mem.get(lab, [0])):.0f}"
    )
for i in range(3):
    g0, _, t0 = row(f"text{i}_gguf")
    for p in ("v3", "all"):
        g, _, t = row(f"text{i}_{p}")
        print(
            f"text{i} {p}: {st.median(g):.2f} ms, gguf {st.median(g0):.2f}, / gguf {st.median(g) / st.median(g0):.3f}, tokens equal {sum(a == b for a, b in zip(t, t0))}/{len(t0)}"
        )
