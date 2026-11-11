"""Section 83 (predictions BZ): run_bz.sh's single products by rows per block, and per-token times of six models.

    python bz_table.py <gen79 dir>     # bz_table.json in that dir, summary printed

Single products: time per product (median of a process's 21 computes), each library / nw1 as the median over rounds
of the per-round ratio; output bytes (`out_fnv`) of each row variant against the library with the same warps and one
row. Models: `median_token_ms` of round 1, each configuration / nw1 as the median of per-round ratios, and whether
its generated tokens equal nw1's.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

LIBS = ("nw1", "nw2", "nw4", "nw1r2", "nw1r4", "nw2r2", "nw2r4", "nw4r2", "nw4r4b")
BASE = {lib: "nw" + lib[2] for lib in LIBS}  # same warps, one row
CONFIGS = ("nw1", "nw1r4", "nw2r2", "nw4r4b")
BENCH = re.compile(r"bz_(nw\w+?)_(q4_K|q6_K|q8_0)_K(\d+)_N(\d+)_r(\d+)\.json$")
GEN = re.compile(r"^(q\w+?)_(nw1|nw1r4|nw2r2|nw4r4b)_r(\d+)\.out$")
TOKEN = re.compile(r"^round 1 gen n=\d+ .*median_token_ms ([0-9.]+)")


def bench(d: Path) -> dict:
    recs = {}
    for p in d.glob("bz_*.json"):
        m = BENCH.search(p.name)
        if m and m.group(1) in LIBS and p.read_text().strip():
            key = (
                m.group(1),
                m.group(2),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
            )
            recs[key] = json.loads(p.read_text())
    rows = {}
    for t, k, n in sorted({(t, k, n) for (_, t, k, n, _) in recs}):
        rounds = [
            r
            for r in sorted(
                {r for (_, tt, kk, nn, r) in recs if (tt, kk, nn) == (t, k, n)}
            )
            if all((lib, t, k, n, r) in recs for lib in LIBS)
        ]
        if not rounds:
            continue
        us = {
            lib: [recs[(lib, t, k, n, r)]["us_median"] for r in rounds] for lib in LIBS
        }
        fnv = {
            lib: {recs[(lib, t, k, n, r)]["out_fnv"] for r in rounds} for lib in LIBS
        }
        rows[f"{t}_K{k}_N{n}"] = {
            "type": t,
            "K": k,
            "N": n,
            "us": {lib: statistics.median(v) for lib, v in us.items()},
            "over_nw1": {
                lib: statistics.median(a / b for a, b in zip(us[lib], us["nw1"]))
                for lib in LIBS
            },
            "same_bytes_as_base": {
                lib: len(fnv[lib]) == 1 and fnv[lib] == fnv[BASE[lib]] for lib in LIBS
            },
        }
    return rows


def run_out(path: Path) -> tuple[float | None, str | None]:
    ms, tokens = None, None
    for line in path.read_text().splitlines():
        m = TOKEN.match(line)
        if m:
            ms = float(m.group(1))
        if line.startswith("tokens") and tokens is None:
            tokens = line
    return ms, tokens


def models(d: Path) -> dict:
    runs = {}
    for p in d.glob("*_r*.out"):
        m = GEN.match(p.name)
        if m:
            runs[(m.group(1), m.group(2), int(m.group(3)))] = run_out(p)
    out = {}
    for f in sorted({f for (f, _, _) in runs}):
        rounds = [
            r
            for r in sorted({r for (ff, _, r) in runs if ff == f})
            if all((f, c, r) in runs and runs[(f, c, r)][0] for c in CONFIGS)
        ]
        if not rounds:
            continue
        ms = {c: [runs[(f, c, r)][0] for r in rounds] for c in CONFIGS}
        tok = {c: {runs[(f, c, r)][1] for r in rounds} for c in CONFIGS}
        out[f] = {
            "ms": {c: statistics.median(v) for c, v in ms.items()},
            "over_nw1": {
                c: statistics.median(a / b for a, b in zip(ms[c], ms["nw1"]))
                for c in CONFIGS
            },
            "tokens_equal_nw1": {
                c: len(tok[c]) == 1 and tok[c] == tok["nw1"] for c in CONFIGS
            },
        }
    return out


def main():
    d = Path(sys.argv[1])
    res = {"bench": bench(d), "models": models(d)}
    (d / "bz_table.json").write_text(json.dumps(res, indent=1) + "\n")
    print(
        "shape              " + " ".join(f"{lib:>7s}" for lib in LIBS) + "  same bytes"
    )
    for k, r in res["bench"].items():
        print(
            f"{k:18s} "
            + " ".join(f"{r['over_nw1'][lib]:7.3f}" for lib in LIBS)
            + f"  {sum(r['same_bytes_as_base'].values())}/{len(LIBS)}"
        )
    for f, r in res["models"].items():
        print(
            f"{f:10s} "
            + "  ".join(
                f"{c} {r['ms'][c]:.3f} ms ({r['over_nw1'][c]:.3f}, tokens {'=' if r['tokens_equal_nw1'][c] else '!='})"
                for c in CONFIGS
            )
        )


if __name__ == "__main__":
    main()
