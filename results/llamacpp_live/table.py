#!/usr/bin/env python3
"""Tables of results/llamacpp_live: eval time (median of rounds) and device memory (from each run's monitor: the peak of the whole run, load included, and the median of the samples with the GPU at least 50% busy, which is the evaluation)."""

import glob
import os
import re
import statistics as st
from pathlib import Path

d = os.path.dirname(os.path.abspath(__file__))
L = Path(os.path.join(d, "run_live.log")).read_text().splitlines()
ev = {}
for l in L:
    m = re.match(
        r"(\w+?)_(b\d+)_(gguf|gqz|live1|live2)_r\d+: exit (\d+), eval ([\d.]+) s", l
    )
    if m:
        assert m[4] == "0", l
        ev.setdefault((m[1], m[2], m[3]), []).append(float(m[5]))


def mem(path):
    v = []
    for r in Path(path).read_text(errors="replace").splitlines():
        p = r.split(",")
        if len(p) >= 5:
            try:
                v.append((float(p[3]), float(p[4])))
            except ValueError:
                pass
    busy = [m for u, m in v if u >= 50]
    return max(m for _, m in v), (st.median(busy) if busy else 0)


print(
    "file batch mode | eval s median | rounds | / gguf | peak memory.used MiB, max of rounds | memory.used while busy, median"
)
for (f, b, mode), x in sorted(ev.items()):
    base = st.median(ev[(f, b, "gguf")])
    ms = [mem(p) for p in glob.glob(os.path.join(d, f"{f}_{b}_{mode}_r*.gpu.csv"))]
    print(
        f"{f} {b} {mode} | {st.median(x):.3f} | {x} | {st.median(x) / base:.3f} | {max(a for a, _ in ms):.0f} | {st.median(c for _, c in ms):.0f}"
    )
