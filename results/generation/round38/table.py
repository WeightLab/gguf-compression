"""PREDICTIONS AP1-AP2: prompt ms at round 2 per file, size and path (median of processes); totals of dequantizing and product over the process, as a share of both.

python3 table.py run_ap.log
"""

import re
import statistics as st
import sys


def main():
    t, d = {}, {}
    with open(sys.argv[1]) as f:
        for line in f:
            m = re.match(
                r"(\w+?)_(128|512)_(mmq|off|time)_r\d+: exit (\d+), .*prompt_ms ([0-9.]+)",
                line,
            )
            if not m:
                continue
            t.setdefault((m[1], int(m[2]), m[3]), []).append(float(m[5]))
            c = re.search(r"dequantize ([0-9.]+) ms, product ([0-9.]+) ms", line)
            if c:
                d.setdefault((m[1], int(m[2])), []).append((float(c[1]), float(c[2])))
    print(
        "file tokens: mmq ms, cuBLAS ms, cuBLAS / mmq; dequantize share of (dequantize + product); cuBLAS without dequantizing / mmq (estimate)"
    )
    for f, n in sorted(d):
        q = st.median(t[(f, n, "mmq")])
        o = st.median(t[(f, n, "off")])
        share = st.median(a / (a + b) for a, b in d[(f, n)])
        print(
            f"{f} {n}: {q:.1f}, {o:.1f}, {o / q:.3f}; {share:.3f}; {o * (1 - share) / q:.3f}"
        )


if __name__ == "__main__":
    main()
