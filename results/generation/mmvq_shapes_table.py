"""Section 81 (predictions BX): table of run_bx.sh's timings of one quantized product by warps per block.

    python mmvq_shapes_table.py <gen77 dir>     # bx_table.txt and bx_table.json in that dir, and the BX checks

Per (type, K, N): time per product at 1, 2 and 4 warps (median of the 21 timed computes of each process), the ratios
1/4 and 2/4 warps as the median over rounds of each round's ratio, and the K loop's use of the block at each warp
count. In `mul_mat_vec_q` a block of `nw` warps covers `nw * s` weight blocks per iteration of its K loop (`s` =
vdr * 32 / qi: 2 for Q4_K and Q6_K, 8 for Q8_0, with vdr 2 for all three in this tree); a row of `b` = K / qk weight blocks takes ceil(b / (nw s))
iterations, and `use` = b / (iterations * nw s) is the share of thread-iterations with a block to read (the last
iteration leaves the rest idle).
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

QK = {"q4_K": 256, "q6_K": 256, "q8_0": 32}
S1 = {"q4_K": 2, "q6_K": 2, "q8_0": 8}  # weight blocks per K-loop iteration per warp
LIBS = ("nw1", "nw2", "nw4")
WIDTH_N = 4096
ROWS_K = 2048
NAME = re.compile(
    r"bx_(nw1|nw2|nw4|mutant)_(q4_K|q6_K|q8_0)_K(\d+)_N(\d+)_r(\d+)\.json$"
)


def loop_use(t: str, k: int, nw: int) -> tuple[int, float]:
    """(iterations, share of thread-iterations with a block) of one row at nw warps per block."""
    b = k // QK[t]
    per = nw * S1[t]
    it = math.ceil(b / per)
    return it, b / (it * per)


def load(d: Path) -> dict:
    """{(lib, type, K, N, round): record} from the bx_*.json files."""
    runs = {}
    for p in sorted(d.glob("bx_*.json")):
        m = NAME.search(p.name)
        if not m or not p.read_text().strip():
            continue
        lib, t, k, n, r = (
            m.group(1),
            m.group(2),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
        runs[(lib, t, k, n, r)] = json.loads(p.read_text())
    return runs


def table(runs: dict) -> dict:
    rows = {}
    shapes = sorted({(t, k, n) for (lib, t, k, n, r) in runs if lib in LIBS and r > 0})
    for t, k, n in shapes:
        rounds = sorted(
            {
                r
                for (lib, tt, kk, nn, r) in runs
                if (tt, kk, nn) == (t, k, n) and r > 0 and lib in LIBS
            }
        )
        rounds = [r for r in rounds if all((lib, t, k, n, r) in runs for lib in LIBS)]
        if not rounds:
            continue
        us = {
            lib: [runs[(lib, t, k, n, r)]["us_median"] for r in rounds] for lib in LIBS
        }
        row = {
            "type": t,
            "K": k,
            "N": n,
            "rounds": rounds,
            "us": {lib: statistics.median(v) for lib, v in us.items()},
            "r1_4": statistics.median(a / b for a, b in zip(us["nw1"], us["nw4"])),
            "r2_4": statistics.median(a / b for a, b in zip(us["nw2"], us["nw4"])),
            "rel_l2_max": max(
                runs[(lib, t, k, n, r)]["rel_l2"] for lib in LIBS for r in rounds
            ),
        }
        for nw in (1, 2, 4):
            row[f"it{nw}"], row[f"use{nw}"] = loop_use(t, k, nw)
        rows[f"{t}_K{k}_N{n}"] = row
    return rows


def mutant_check(runs: dict, limit: float = 0.02) -> dict:
    """rel L2 of the mutant (a K block dropped) and of the 4-warp library on the same shapes, round 0."""
    out = {}
    for (lib, t, k, n, r), rec in runs.items():
        if r == 0:
            out.setdefault(f"{t}_K{k}_N{n}", {})[lib] = rec["rel_l2"]
    return {
        s: {
            **v,
            "mutant_fails": v.get("mutant", 0) > limit,
            "nw4_passes": v.get("nw4", 1) <= limit,
        }
        for s, v in out.items()
    }


def checks(rows: dict) -> dict:
    """The BX predictions evaluated on the table (the ranges are PREDICTIONS.md's)."""
    res = {}
    for t in QK:
        width = [
            r
            for r in rows.values()
            if r["type"] == t and r["N"] == WIDTH_N and 1536 <= r["K"] <= 12288
        ]
        low = [r["r1_4"] for r in width if r["use4"] < 1]
        full = [r["r1_4"] for r in width if r["use4"] == 1]
        res[f"BX1_{t}"] = {
            "mean_use4_below_1": statistics.mean(low),
            "mean_use4_1": statistics.mean(full),
            "difference": statistics.mean(full) - statistics.mean(low),
        }
        by_k = {
            r["K"]: r["r1_4"]
            for r in rows.values()
            if r["type"] == t and r["N"] == WIDTH_N
        }
        res[f"BX2_{t}"] = {
            "K2048": by_k.get(2048),
            "K16384": by_k.get(16384),
            "rise": by_k[16384] - by_k[2048]
            if 2048 in by_k and 16384 in by_k
            else None,
        }
        by_n = {
            r["N"]: r["r1_4"]
            for r in rows.values()
            if r["type"] == t and r["K"] == ROWS_K and r["N"] >= 1024
        }
        res[f"BX5_{t}"] = {
            "by_N": by_n,
            "spread": max(by_n.values()) - min(by_n.values()) if by_n else None,
        }
        both = [r for r in rows.values() if r["type"] == t and r["use2"] == 1]
        res[f"BX7_{t}"] = {
            "shapes": len(both),
            "between": sum(r["r1_4"] <= r["r2_4"] <= 1 for r in both),
        }
    return res


def main():
    d = Path(sys.argv[1])
    runs = load(d)
    rows = table(runs)
    out = {"rows": rows, "mutant": mutant_check(runs), "checks": checks(rows)}
    (d / "bx_table.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = [
        "type  K      N      us nw1   us nw2   us nw4   1/4    2/4    it1 it2 it4 use2  use4  relL2max"
    ]
    for r in rows.values():
        lines.append(
            f"{r['type']:5s} {r['K']:<6d} {r['N']:<6d} {r['us']['nw1']:8.2f} {r['us']['nw2']:8.2f} {r['us']['nw4']:8.2f} "
            f"{r['r1_4']:.3f}  {r['r2_4']:.3f}  {r['it1']:3d} {r['it2']:3d} {r['it4']:3d} {r['use2']:.3f} {r['use4']:.3f} "
            f"{r['rel_l2_max']:.2e}"
        )
    (d / "bx_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(out["mutant"], indent=1))
    print(json.dumps(out["checks"], indent=1))


if __name__ == "__main__":
    main()
