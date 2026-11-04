"""Whole restores of v3 and v5 (results/gpu_restore/*.json, RESULTS section 29): medians over rounds of the decode kernels' time and of all kernels'
time, and time v5 / time v3 on the same container. Writes the table to stdout.

    python gpu_restore_table.py results/gpu_restore
"""

import json
import pathlib
import re
import statistics
import sys

DECODE = ("decode3", "decode7_64", "decode7_32", "decode7_16r")


def load(d):
    rows = {}
    for p in sorted(pathlib.Path(d).glob("*_v[35]_r[0-9].json")):
        m = re.fullmatch(r"(.+)_B(\d+)_v(\d)_r(\d)\.json", p.name)
        j = json.loads(p.read_text())
        pk = j["per_kernel_s"]
        rows.setdefault((m[1], int(m[2])), {}).setdefault(int(m[3]), []).append(
            (
                sum(pk.get(k, 0.0) for k in DECODE),
                j["kernel_s"],
                j["bytes"],
                [k for k in pk if k in DECODE],
                j["wall_s"],
            )
        )
    return rows


def table(rows):
    out = [
        "container | B | decode v3 s | decode v5 s | v5/v3 decode | all kernels v3 s | v5 s | v5/v3 all | GB/s all v5 | kernels v5 | wall v3 s | wall v5 s | rounds"
    ]
    for (s, b), v in sorted(rows.items()):
        d3, d5 = (statistics.median(x[0] for x in v[k]) for k in (3, 5))
        a3, a5 = (statistics.median(x[1] for x in v[k]) for k in (3, 5))
        out.append(
            f"{s} | {b} | {d3:.4f} | {d5:.4f} | {d5 / d3:.3f} | {a3:.4f} | {a5:.4f} | {a5 / a3:.3f} | "
            f"{v[5][0][2] / a5 / 1e9:.3f} | {'+'.join(sorted(v[5][0][3]))} | "
            f"{statistics.median(x[4] for x in v[3]):.2f} | {statistics.median(x[4] for x in v[5]):.2f} | {len(v[3])},{len(v[5])}"
        )
    return out


if __name__ == "__main__":
    print("\n".join(table(load(sys.argv[1]))))
