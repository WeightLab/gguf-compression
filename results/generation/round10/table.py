"""Per token, all coded: median over the processes of each one's last round. Reads the .out files next to it."""

import re
import statistics
from collections import defaultdict
from pathlib import Path

d = Path(__file__).parent
v = defaultdict(list)
for p in d.glob("*.out"):
    m = re.fullmatch(r"(.+)_r(\d)\.out", p.name)
    if not m:
        continue
    t = re.findall(r"median_token_ms ([0-9.]+)", p.read_text())
    if t:
        v[m[1]].append(float(t[-1]))
base = statistics.median(v["gguf"])
print("run, processes, median ms per token, lowest, highest, / gguf with mmv_bf16")
for k, x in sorted(v.items(), key=lambda kv: statistics.median(kv[1])):
    print(
        f"{k}, {len(x)}, {statistics.median(x):.3f}, {min(x):.3f}, {max(x):.3f}, {statistics.median(x) / base:.3f}"
    )
