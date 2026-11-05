#!/usr/bin/env python3
"""Table of the overflow runs: eval of 128 tokens at batch 1 by -ngl, median and range of the rounds, per token against the .gguf. Usage: table_ngl.py run_ngl.log"""
import re, statistics as st, sys
d = {}
for l in open(sys.argv[1]):
    m = re.match(r"n(\d+)_(gguf|slot|fused)_r\d: exit (\d+), eval ([\d.]+) s, peak memory.used (\d+) MiB, median memory.used during eval (\d+)", l)
    if m:
        assert m[3] == "0", l
        d.setdefault((int(m[1]), m[2]), []).append((float(m[4]), int(m[5]), int(m[6])))
print("ngl mode | eval s median | min-max | median / gguf median | extra ms per token, medians | extra, minima | peak MiB | median memory.used MiB")
for n in (99, 21, 14, 7, 0):
    g = [x[0] for x in d[(n, "gguf")]]
    for mode in ("gguf", "slot", "fused"):
        v = d[(n, mode)]
        e = [x[0] for x in v]
        print(f"{n} {mode} | {st.median(e):.3f} | {min(e):.3f}-{max(e):.3f} | {st.median(e)/st.median(g):.3f} | {(st.median(e)-st.median(g))/128*1000:.1f} | {(min(e)-min(g))/128*1000:.1f} | {max(x[1] for x in v)} | {st.median(x[2] for x in v):.0f}")
