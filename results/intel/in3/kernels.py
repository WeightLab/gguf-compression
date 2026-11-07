"""Share of GPU time per kernel over one token at batch 1, from llama.cpp's cl_profiling.csv (GGML_OPENCL_PROFILING): the last graph in the file.

    python3 kernels.py cl_profiling.csv.gz
"""

import csv
import gzip
import sys


def main():
    with gzip.open(sys.argv[1], "rt") as f:
        rows = list(csv.reader(f))[1:]
    starts = [i for i, r in enumerate(rows) if r[0] == "attn_norm-0"]
    print(f"{len(starts)} graphs in the file")
    last = rows[starts[-1] :]
    total = sum(float(r[2]) for r in last)
    by = {}
    for r in last:
        k = by.setdefault(r[1], [0.0, 0])
        k[0] += float(r[2])
        k[1] += 1
    print(f"last graph: {len(last)} kernels, {total:.1f} ms in kernels, output size of first row {last[0][5]}")
    for name, (ms, n) in sorted(by.items(), key=lambda x: -x[1][0]):
        print(f"{name}: {ms:.2f} ms, {100 * ms / total:.1f}%, {n} launches")
    mm = [r for r in last if "mul_m" in r[1]]
    for r in sorted(mm, key=lambda r: -float(r[2]))[:6]:
        print(r[0], r[1], r[2], "global", r[3], "local", r[4], "out", r[5])


if __name__ == "__main__":
    main()
