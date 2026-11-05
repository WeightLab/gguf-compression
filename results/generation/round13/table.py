"""Per token without LLAMA_MMVQ_LOG: median over the processes of each one's last round, by file and warps. Reads the .out files next to it."""

import re
import statistics
from collections import defaultdict
from pathlib import Path

d = Path(__file__).parent
v = defaultdict(list)
tok = defaultdict(set)
for p in d.glob("*_r?.out"):
    m = re.fullmatch(r"(.+)_(nw\d+)_r\d\.out", p.name)
    if not m:
        continue
    s = p.read_text(errors="replace")
    t = re.findall(r"median_token_ms ([0-9.]+)", s)
    if t:
        v[m[1], m[2]].append(float(t[-1]))
    tok[m[1], m[2]].add(re.search(r"^tokens .*$", s, re.MULTILINE)[0])
print(
    "file, 4 warps ms (lowest-highest), 1 warp / 4, 2 warps / 4, tokens same as 4 warps at 1, at 2"
)
for f in sorted({k[0] for k in v}):
    b = statistics.median(v[f, "nw4"])
    print(
        f"{f}, {b:.3f} ({min(v[f, 'nw4']):.3f}-{max(v[f, 'nw4']):.3f}), "
        f"{statistics.median(v[f, 'nw1']) / b:.3f}, {statistics.median(v[f, 'nw2']) / b:.3f}, "
        f"{tok[f, 'nw1'] == tok[f, 'nw4']}, {tok[f, 'nw2'] == tok[f, 'nw4']}"
    )
