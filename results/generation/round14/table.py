"""New default against the 1-warp library of run_q2.sh, and each against the 4 warps of round13: median over the processes of each one's last round."""

import re
import statistics
from collections import defaultdict
from pathlib import Path

d = Path(__file__).parent


def read(folder, tag):
    v, tok = defaultdict(list), defaultdict(set)
    for p in folder.glob("*_r?.out"):
        m = re.fullmatch(rf"(.+)_{tag}_r\d\.out", p.name)
        if not m:
            continue
        s = p.read_text(errors="replace")
        v[m[1]].append(float(re.findall(r"median_token_ms ([0-9.]+)", s)[-1]))
        tok[m[1]].add(re.search(r"^tokens .*$", s, re.MULTILINE)[0])
    return v, tok


new, tn = read(d, "new")
lib, tl = read(d, "lib1")
old, _ = read(d.parent / "round13", "nw4")
print(
    "file, new ms (lowest-highest), new / 1-warp library, tokens same as library, 4 warps ms (round13), new / 4 warps"
)
for f in sorted(new):
    n = statistics.median(new[f])
    o = statistics.median(old[f])
    print(
        f"{f}, {n:.3f} ({min(new[f]):.3f}-{max(new[f]):.3f}), {n / statistics.median(lib[f]):.3f}, "
        f"{tn[f] == tl[f]}, {o:.3f}, {n / o:.3f}"
    )
