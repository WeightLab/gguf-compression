"""Medians of results/ternary_dot/<machine>/*.tsv (ternary_dot.cpp): G weights/s per kernel and thread count, and the ratios of
the predictions (time A / time B on the same tensor). Writes results/ternary_dot/table.txt. Run from the repository root.
The first run, which created the threads anew for every pass, is in results/ternary_dot/run1_threads_per_pass/."""

import collections
import glob
import statistics as st

RATIOS = [
    ("mask_avx2_lut", "tq2_ggml"),
    ("tq1_ggml", "tq2_ggml"),
    ("mask_avx2_lut", "tq1_ggml"),
    ("mask_scalar", "tq2_ggml"),
    ("mask_scalar", "tq1_ggml"),
    ("mask_avx2_pdep", "mask_avx2_lut"),
]


def read(path):
    rows = collections.defaultdict(list)
    sums = collections.defaultdict(set)
    for line in open(path):
        if line.startswith("#") or line.startswith("kernel"):
            continue
        k, th, r, passes, s, gw, c = line.rstrip("\n").split("\t")
        rows[(k, int(th))].append((float(s), float(gw)))
        sums[int(th)].add(float(c) / int(passes))
    return rows, sums


L = []
for mach in ("devbox", "desktop"):
    L.append(f"== {mach}")
    for path in sorted(glob.glob(f"results/ternary_dot/{mach}/*.tsv")):
        rows, sums = read(path)
        head = next(line for line in open(path) if line.startswith("# ") and " x " in line)
        L.append(path.split("/")[-1] + ": " + head[2:].split(" (mask 1")[0])
        for th in sorted({t for _, t in rows}):
            med = {k: st.median(x[0] for x in v) for (k, t), v in rows.items() if t == th}
            gw = {k: st.median(x[1] for x in v) for (k, t), v in rows.items() if t == th}
            spread = max(max(x[0] for x in v) / min(x[0] for x in v) for (k, t), v in rows.items() if t == th)
            L.append(
                f"  {th} thread(s): "
                + "  ".join(f"{k} {gw[k]:.3f}" for k in sorted(gw))
                + f" G weights/s; slowest/fastest round at most {spread:.2f}"
            )
            L.append(
                "    time ratios: "
                + "  ".join(f"{a}/{b} {med[a] / med[b]:.3f}" for a, b in RATIOS if a in med and b in med)
            )
            vals = sums[th]
            L.append(
                f"    checksums over kernels: relative spread {(max(vals) - min(vals)) / max(abs(v) for v in vals):.2e}"
            )
text = "\n".join(L)
print(text)
open("results/ternary_dot/table.txt", "w").write(text + "\n")
