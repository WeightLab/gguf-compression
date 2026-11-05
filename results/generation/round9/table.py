#!/usr/bin/env python3
"""Medians of round 9 (M10-M14): generated ms per token, rounds 2-3 of each process; tokens against LLAMA_BF16_MMV=0."""

import glob
import re
import statistics as st
from pathlib import Path


def row(lab):
    g, tok = [], None
    for f in sorted(glob.glob(lab + ".out") + glob.glob(lab + "_r*.out")):
        for l in Path(f).read_text(errors="replace").splitlines():
            m = re.match(r"round (\d+) gen .*median_token_ms ([\d.]+)", l)
            if m and (int(m[1]) > 0 or not re.search(r"_r\d\.out$", f)):
                g.append(float(m[2]))
            if l.startswith("tokens") and tok is None:
                tok = l.split()[1:]
    return g, tok


off, rt = row("off")
b = st.median(off)
for lab in ("off", "rule", "slot_off", "slot_rule", "all"):
    g, t = row(lab)
    print(
        f"{lab}: {st.median(g):.2f} ms ({min(g):.2f}-{max(g):.2f}), / off {st.median(g) / b:.3f}, tokens equal {sum(x == y for x, y in zip(t, rt, strict=True))}/128"
    )
for lab in ("text0", "text1", "text2", "ngl14"):
    g0, t0 = row(f"{lab}_off")
    g1, t1 = row(f"{lab}_rule")
    print(
        f"{lab}: off {st.median(g0):.2f}, rule {st.median(g1):.2f}, / off {st.median(g1) / st.median(g0):.3f}, tokens equal {sum(x == y for x, y in zip(t0, t1, strict=True))}/{len(t0)}"
    )
