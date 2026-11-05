#!/usr/bin/env python3
"""Medians of round 8 (L1-L3): generated ms per token, rounds 2-3 of each process; tokens against the .gguf's."""

import glob
import re
import statistics as st
from pathlib import Path

labs = []
for f in sorted(glob.glob("*_r1.out")):
    labs.append(f[:-7])
ref = None
for f in sorted(glob.glob("gguf_r*.out")):
    for l in Path(f).read_text(errors="replace").splitlines():
        if l.startswith("tokens"):
            ref = l.split()[1:]
            break


def row(lab):
    g = []
    eq = 128
    h = set()
    for f in sorted(glob.glob(lab + "_r*.out")):
        for l in Path(f).read_text(errors="replace").splitlines():
            m = re.match(
                r"round (\d+) gen n=(\d+) total_ms ([\d.]+) median_token_ms ([\d.]+).*hash (\w+)",
                l,
            )
            if m:
                h.add(m[5])
                if int(m[1]) > 0:
                    g.append(float(m[4]))
            if l.startswith("tokens"):
                eq = min(eq, sum(a == b for a, b in zip(l.split()[1:], ref)))
    return g, eq, h


base = st.median(row("gguf")[0])
for lab in ["gguf"] + [x for x in labs if x != "gguf"]:
    g, eq, h = row(lab)
    print(
        f"{lab}: {st.median(g):.2f} ms ({min(g):.2f}-{max(g):.2f}), / gguf {st.median(g) / base:.3f}, tokens equal {eq}/128, hashes {len(h)}"
    )
