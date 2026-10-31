"""Medians over the rounds of run_gpu_repeats.sh: total kernel time and decode time per container and
version, the v_a / v_b ratio of medians, and the spread (max / min over rounds).

    python repeats_table.py results/gpu_decode/gtx1050ti_v3b/repeats TAG 2 3 > .../table.txt
"""

import glob
import json
import re
import statistics
import sys

d, tag, va, vb = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
runs = {}
for f in glob.glob(f"{d}/{tag}_*_v*_r*.json"):
    m = re.search(rf"{re.escape(tag)}_(.+)_B(\d+)_v(\d)_r(\d+)\.json$", f)
    with open(f) as fh:
        j = json.load(fh)
    dec = sum(v for k, v in j["per_kernel_s"].items() if k.startswith("decode"))
    runs.setdefault((m.group(1), int(m.group(2)), m.group(3)), []).append((j["kernel_s"], dec, j["bytes"]))
print(f"container | B | rounds | v{va} total median s (max/min) | v{vb} total median s (max/min) | v{va}/v{vb} total"
      f" | v{va}/v{vb} decode | v{vb} GB/s")
for stem, B in sorted({(s, B) for s, B, _ in runs}):
    a, b = runs[(stem, B, va)], runs[(stem, B, vb)]
    ta, tb = [x[0] for x in a], [x[0] for x in b]
    da, db = statistics.median(x[1] for x in a), statistics.median(x[1] for x in b)
    ma, mb = statistics.median(ta), statistics.median(tb)
    print(f"{stem} | {B} | {len(a)}/{len(b)} | {ma:.3f} ({max(ta) / min(ta):.2f}) | {mb:.3f} ({max(tb) / min(tb):.2f}) |"
          f" {ma / mb:.2f} | {da / db:.2f} | {b[0][2] / mb / 1e9:.2f}")
