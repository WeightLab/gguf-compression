"""Medians of three rounds from run_load.log: elapsed, peak RSS, the loader's decode times. Ratios: time A / time B on the same file."""
import re
import statistics as st
import sys

rows = {}
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) round (\d) (gguf|gqz GPU|gqz CPU): exit 0, peak RSS (\d+) kB, elapsed (\d+):([\d.]+), (.*)", line)
    if not m:
        continue
    g = re.search(r"on the GPU: ([\d.]+) ms total, ([\d.]+) ms uploads, ([\d.]+) ms kernels(?:, ([\d.]+) ms copies)?", m[7])
    d = re.search(r"(\d+) coded tensors decoded in ([\d.]+) ms", m[7])
    n = re.search(r"GQZ2: (\d+) of them", m[7])
    rows.setdefault(m[1], {}).setdefault(m[3], []).append(
        (int(m[5]) * 60 + float(m[6]), int(m[4]), float(g[1]) if g else 0.0, float(g[2]) if g else 0.0, float(g[3]) if g else 0.0, float(d[2]) if d else 0.0, int(n[1]) if n else 0, int(d[1]) if d else 0)
    )
med = lambda k, way, i: st.median(x[i] for x in rows[k][way])
print("file | gguf s | gqz GPU s | gqz CPU s | GPU/gguf | GPU/CPU | gqz GPU decode total ms | of it GPU path ms | uploads ms | kernels ms | gqz CPU decode ms | on GPU / coded | RSS GPU/gguf | gguf elapsed, rounds")
for k in rows:
    a, b, c = (med(k, w, 0) for w in ("gguf", "gqz GPU", "gqz CPU"))
    print(f"{k} | {a:.2f} | {b:.2f} | {c:.2f} | {b / a:.2f} | {b / c:.2f} | {med(k, 'gqz GPU', 5):.0f} | {med(k, 'gqz GPU', 2):.0f} | {med(k, 'gqz GPU', 3):.0f} | {med(k, 'gqz GPU', 4):.0f} | {med(k, 'gqz CPU', 5):.0f} | {rows[k]['gqz GPU'][0][6]}/{rows[k]['gqz GPU'][0][7]} | {med(k, 'gqz GPU', 1) / med(k, 'gguf', 1):.3f} | {[x[0] for x in rows[k]['gguf']]}")
