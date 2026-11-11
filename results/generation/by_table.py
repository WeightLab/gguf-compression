"""Section 82 (predictions BY): run_by.sh's single products with the two interventions, per-token times of six models
at 1 and 4 warps, and their per-node profiles.

    python by_table.py <gen78 dir>     # by_table.json in that dir, summary printed

Single products: time per product (median of the 21 computes of a process), ratios as the median over rounds of each
round's ratio. Models: `median_token_ms` of round 1 of `llama-gqz-prof`, ratios as the median over rounds of each
round's ratio. Profiles: the `PROF gen1 node MUL_MAT` lines (time summed over the round's calls of each node name),
microseconds per generated token.
"""

from __future__ import annotations

import gzip
import json
import re
import statistics
import sys
from pathlib import Path

LIBS = ("nw1", "nw4", "nw4nored", "nw4r4")
CONFIGS = ("nw1", "nw4", "nw4sk0")
BENCH = re.compile(
    r"by_(nw1|nw4|nw4nored|nw4r4)_(q4_K|q6_K|q8_0)_K(\d+)_N(\d+)_r(\d+)\.json$"
)
GEN = re.compile(r"^(q\w+?)_(nw1|nw4|nw4sk0)_r(\d+)\.out$")
TOKEN = re.compile(r"^round 1 gen n=(\d+) .*median_token_ms ([0-9.]+)")
NODE = re.compile(
    r"^PROF gen1 node MUL_MAT (\S+) .*src0=(\S+) (\d+)x(\d+) .* n=(\d+) us=(\d+)"
)


def bench(d: Path) -> dict:
    us = {}
    for p in d.glob("by_*.json"):
        m = BENCH.search(p.name)
        if m and p.read_text().strip():
            rec = json.loads(p.read_text())
            us[
                (
                    m.group(1),
                    m.group(2),
                    int(m.group(3)),
                    int(m.group(4)),
                    int(m.group(5)),
                )
            ] = rec
    rows = {}
    for t, k, n in sorted({(t, k, n) for (_, t, k, n, _) in us}):
        rounds = [
            r
            for r in sorted(
                {r for (_, tt, kk, nn, r) in us if (tt, kk, nn) == (t, k, n)}
            )
            if all((lib, t, k, n, r) in us for lib in LIBS)
        ]
        if not rounds:
            continue
        v = {lib: [us[(lib, t, k, n, r)]["us_median"] for r in rounds] for lib in LIBS}

        def ratio(a: str, b: str, v: dict = v) -> float:
            return statistics.median(x / y for x, y in zip(v[a], v[b]))

        rows[f"{t}_K{k}_N{n}"] = {
            "type": t,
            "K": k,
            "N": n,
            "us": {lib: statistics.median(x) for lib, x in v.items()},
            "nw1/nw4": ratio("nw1", "nw4"),
            "nored/nw4": ratio("nw4nored", "nw4"),
            "r4/nw1": ratio("nw4r4", "nw1"),
            "r4/nw4": ratio("nw4r4", "nw4"),
            "rel_l2": {
                lib: max(us[(lib, t, k, n, r)]["rel_l2"] for r in rounds)
                for lib in LIBS
            },
        }
    return rows


def token_ms(path: Path) -> float | None:
    for line in path.read_text().splitlines():
        m = TOKEN.match(line)
        if m:
            return float(m.group(2))
    return None


def models(d: Path) -> dict:
    ms = {}
    for p in d.glob("*_r*.out"):
        m = GEN.match(p.name)
        if m and not p.name.startswith("prof_"):
            v = token_ms(p)
            if v is not None:
                ms[(m.group(1), m.group(2), int(m.group(3)))] = v
    out = {}
    for f in sorted({f for (f, _, _) in ms}):
        rounds = [
            r
            for r in sorted({r for (ff, _, r) in ms if ff == f})
            if all((f, c, r) in ms for c in CONFIGS)
        ]
        if not rounds:
            continue
        v = {c: [ms[(f, c, r)] for r in rounds] for c in CONFIGS}
        out[f] = {
            "ms": {c: statistics.median(x) for c, x in v.items()},
            "nw1/nw4": statistics.median(a / b for a, b in zip(v["nw1"], v["nw4"])),
            "sk0/nw4": statistics.median(a / b for a, b in zip(v["nw4sk0"], v["nw4"])),
        }
    return out


def profile(path: Path) -> dict:
    """{node name: (type, K, N, us per generated token)} from one gzipped profile."""
    with gzip.open(path, "rt") as f:
        text = f.read().splitlines()
    tokens = None
    for line in text:
        if (
            line.startswith("PROF gen1 node")
            and " n=" in line
            and "result_output" in line
        ):
            tokens = int(re.search(r" n=(\d+)", line).group(1))
    nodes = {}
    for line in text:
        m = NODE.match(line)
        if m:
            name, typ, k, n, _calls, us = m.groups()
            nodes[name] = (typ, int(k), int(n), int(us))
    if tokens is None:
        return {}
    return {
        name: {"type": t, "K": k, "N": n, "us_per_token": us / tokens}
        for name, (t, k, n, us) in nodes.items()
    }


def profiles(d: Path) -> dict:
    out = {}
    for p in d.glob("prof_*_nw1.err.gz"):
        f = p.name[len("prof_") : -len("_nw1.err.gz")]
        parts = {c: profile(d / f"prof_{f}_{c}.err.gz") for c in CONFIGS}
        if not all(parts.values()):
            continue
        groups = {}
        for c, nodes in parts.items():
            for name, rec in nodes.items():
                key = re.sub(r"^node_\d+$", "attn_out", name)
                g = groups.setdefault(
                    key, {"type": rec["type"], "K": rec["K"], "N": rec["N"]}
                )
                g[c] = g.get(c, 0.0) + rec["us_per_token"]
        total = {c: sum(g.get(c, 0.0) for g in groups.values()) for c in CONFIGS}
        diff = total["nw4"] - total["nw1"]
        for g in groups.values():
            g["share_of_diff"] = (
                (g.get("nw4", 0) - g.get("nw1", 0)) / diff if diff else None
            )
        out[f] = {"nodes": groups, "total_us_per_token": total}
    return out


def main():
    d = Path(sys.argv[1])
    res = {"bench": bench(d), "models": models(d), "profiles": profiles(d)}
    (d / "by_table.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, r in res["bench"].items():
        print(
            f"{k:18s} nw1/nw4 {r['nw1/nw4']:.3f}  nored/nw4 {r['nored/nw4']:.3f}  "
            f"r4/nw1 {r['r4/nw1']:.3f}  r4/nw4 {r['r4/nw4']:.3f}  relL2 r4 {r['rel_l2']['nw4r4']:.2e} "
            f"nored {r['rel_l2']['nw4nored']:.2e}"
        )
    for f, r in res["models"].items():
        print(
            f"{f:10s} ms {r['ms']}  nw1/nw4 {r['nw1/nw4']:.3f}  sk0/nw4 {r['sk0/nw4']:.3f}"
        )
    for f, p in res["profiles"].items():
        print(f, {c: round(v, 1) for c, v in p["total_us_per_token"].items()})
        for name, g in sorted(
            p["nodes"].items(),
            key=lambda kv: -(kv[1].get("nw4", 0) - kv[1].get("nw1", 0)),
        ):
            print(
                f"   {name:14s} {g['type']} {g['K']}x{g['N']}  nw1 {g.get('nw1', 0):8.1f}  "
                f"nw4 {g.get('nw4', 0):8.1f}  sk0 {g.get('nw4sk0', 0):8.1f}  share {g['share_of_diff']:.3f}"
            )


if __name__ == "__main__":
    main()
