"""Section 84 (predictions CA): warps and rows per block at one column, plain and fused products apart.

    python ca_table.py table  <dir>            # ca_table.json in that dir, summary printed
    python ca_table.py choose <dir> <out.h>    # the rule from the libraries' single products, as four #define lines

Single products: `ca_<lib>_<type>_<mode>_K<K>_N<N>_r<round>.json` from mmvq_shapes (mode plain or glu), each library's
time / orig's as the median over rounds of the per-round ratio. A variant `w<W>r<R>` sets W warps and R rows per block
at one column for the five types of the patch, plain and fused alike. Its MMVQ log line (`.err`) must show W x 32
threads, R rows and the fusion its mode implies, its relative L2 must stay under REL_L2_MAX, and with R > 1 its output
bytes must equal those of `w<W>r1` (more rows per block do not change each row's sum).

The rule: for each type and each mode, the valid variant with the lowest geometric mean of time / orig over the mode's
shapes; a variant that fails a check on any shape of that type and mode is out. `orig` is the build's default.
Models: `<model>_<config>_r<round>.out` from llama-gqz-prof, per-token time / orig as the median of per-round ratios,
and whether the generated tokens equal orig's.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

TYPES = ("q4_K", "q5_K", "q6_K", "q8_0", "iq4_xs")
GGML = {
    "q4_K": "GGML_TYPE_Q4_K",
    "q5_K": "GGML_TYPE_Q5_K",
    "q6_K": "GGML_TYPE_Q6_K",
    "q8_0": "GGML_TYPE_Q8_0",
    "iq4_xs": "GGML_TYPE_IQ4_XS",
}
VARIANT = re.compile(r"^w(\d)r(\d)$")
BENCH = re.compile(
    r"^ca_(orig|ca0|mutf|rule|w\dr\d)_(q4_K|q5_K|q6_K|q8_0|iq4_xs)_(plain|glu)_K(\d+)_N(\d+)_r(\d+)\.json$"
)
LOG = re.compile(
    r"^MMVQ (\S+) ncols (\d+) nrows (\d+): threads (\d+), rows per block (\d+), small_k (\d), fused (\d)"
)
GEN = re.compile(r"^(.+)_(orig|ca0|rule|w\dr\d)_r(\d+)\.out$")
TOKEN = re.compile(r"^round 1 gen n=\d+ .*median_token_ms ([0-9.]+)")
REL_L2_MAX = 1e-2


def log_lines(path: Path) -> list[tuple[int, int, int]]:
    """(threads, rows per block, fused) of each MMVQ log line of a run."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        m = LOG.match(line)
        if m:
            out.append((int(m.group(4)), int(m.group(5)), int(m.group(7))))
    return out


def log_ok(lib: str, mode: str, lines: list[tuple[int, int, int]]) -> bool:
    """A variant's runs must launch what its name says, with the fusion the mode implies; other libraries pass."""
    m = VARIANT.match(lib)
    if not m:
        return True
    want = (int(m.group(1)) * 32, int(m.group(2)), int(mode == "glu"))
    return bool(lines) and all(x == want for x in lines)


def bench(d: Path) -> dict:
    recs = {}
    for p in d.glob("ca_*.json"):
        m = BENCH.match(p.name)
        if m and p.read_text().strip():
            lib, t, mode, k, n, r = m.groups()
            rec = json.loads(p.read_text())
            rec["log"] = log_lines(p.with_suffix(".err"))
            recs[(lib, t, mode, int(k), int(n), int(r))] = rec
    libs = sorted({key[0] for key in recs})
    rows = {}
    for t, mode, k, n in sorted({key[1:5] for key in recs}):
        rounds = sorted({key[5] for key in recs if key[1:5] == (t, mode, k, n)})
        rounds = [r for r in rounds if ("orig", t, mode, k, n, r) in recs]
        if not rounds:
            continue
        row = {"type": t, "mode": mode, "K": k, "N": n, "libs": {}}
        for lib in libs:
            rs = [r for r in rounds if (lib, t, mode, k, n, r) in recs]
            if not rs:
                continue
            got = [recs[(lib, t, mode, k, n, r)] for r in rs]
            row["libs"][lib] = {
                "us": statistics.median(g["us_median"] for g in got),
                "over_orig": statistics.median(
                    g["us_median"] / recs[("orig", t, mode, k, n, r)]["us_median"]
                    for g, r in zip(got, rs)
                ),
                "rel_l2": max(g["rel_l2"] for g in got),
                "fnv": sorted({g["out_fnv"] for g in got}),
                "log_ok": all(log_ok(lib, mode, g["log"]) for g in got),
            }
        for lib, v in row["libs"].items():
            m = VARIANT.match(lib)
            base = f"w{m.group(1)}r1" if m and m.group(2) != "1" else None
            v["same_bytes_as_r1"] = (
                None
                if base is None or base not in row["libs"]
                else len(v["fnv"]) == 1 and v["fnv"] == row["libs"][base]["fnv"]
            )
            v["valid"] = (
                v["log_ok"]
                and v["rel_l2"] < REL_L2_MAX
                and v["same_bytes_as_r1"] is not False
            )
        rows[f"{t}_{mode}_K{k}_N{n}"] = row
    return rows


def choose(rows: dict) -> dict:
    """{type: {mode: (lib, geometric mean of time / orig)}} over the variants valid on every shape of the class."""
    out = {}
    for t in TYPES:
        for mode in ("plain", "glu"):
            shapes = [r for r in rows.values() if r["type"] == t and r["mode"] == mode]
            if not shapes:
                continue
            cands = set.intersection(
                *({lib for lib in r["libs"] if VARIANT.match(lib)} for r in shapes)
            )
            best = None
            for lib in sorted(cands):
                if not all(r["libs"][lib]["valid"] for r in shapes):
                    continue
                g = math.exp(
                    statistics.fmean(
                        math.log(r["libs"][lib]["over_orig"]) for r in shapes
                    )
                )
                if best is None or g < best[1]:
                    best = (lib, g)
            if best:
                out.setdefault(t, {})[mode] = best
    return out


def defines(choice: dict) -> str:
    """The four macro lines of mmvq.cu for a choice; a type or mode not chosen keeps the table (0)."""
    lines = []
    for macro, mode, idx in (
        ("GQZ_CA_UW", "plain", 1),
        ("GQZ_CA_UR", "plain", 2),
        ("GQZ_CA_FW", "glu", 1),
        ("GQZ_CA_FR", "glu", 2),
    ):
        expr = "0"
        for t in reversed(TYPES):
            if t in choice and mode in choice[t]:
                v = VARIANT.match(choice[t][mode][0]).group(idx)
                expr = f"((t) == {GGML[t]} ? {v} : {expr})"
        lines.append(f"#define {macro}(t) {expr}")
    return "\n".join(lines) + "\n"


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
    for f in sorted({k[0] for k in runs}):
        cfgs = sorted({k[1] for k in runs if k[0] == f})
        res = {}
        for c in cfgs:
            rs = [
                r
                for (ff, cc, r) in runs
                if ff == f
                and cc == c
                and runs[(f, c, r)][0]
                and runs.get((f, "orig", r), (None,))[0]
            ]
            if not rs:
                continue
            toks = {runs[(f, c, r)][1] for r in rs}
            res[c] = {
                "ms": statistics.median(runs[(f, c, r)][0] for r in rs),
                "over_orig": statistics.median(
                    runs[(f, c, r)][0] / runs[(f, "orig", r)][0] for r in sorted(rs)
                ),
                "rounds": len(rs),
                "tokens_equal_orig": len(toks) == 1
                and toks == {runs[(f, "orig", r)][1] for r in rs},
            }
        out[f] = res
    return out


def main():
    cmd, d = sys.argv[1], Path(sys.argv[2])
    rows = bench(d)
    choice = choose(rows)
    if cmd == "choose":
        Path(sys.argv[3]).write_text(defines(choice))
        for t, v in choice.items():
            print(t, {mode: (lib, round(g, 4)) for mode, (lib, g) in v.items()})
        return
    res = {"bench": rows, "choice": choice, "models": models(d)}
    (d / "ca_table.json").write_text(json.dumps(res, indent=1) + "\n")
    libs = sorted({lib for r in rows.values() for lib in r["libs"]})
    print(f"{'shape':28s} " + " ".join(f"{lib:>6s}" for lib in libs))
    for k, r in rows.items():
        print(
            f"{k:28s} "
            + " ".join(
                (
                    f"{r['libs'][lib]['over_orig']:6.3f}"
                    + ("" if r["libs"][lib]["valid"] else "!")
                    if lib in r["libs"]
                    else "     -"
                )
                for lib in libs
            )
        )
    print(
        "choice",
        {
            t: {m: (lib, round(g, 3)) for m, (lib, g) in v.items()}
            for t, v in choice.items()
        },
    )
    for f, r in res["models"].items():
        print(
            f"{f:12s} "
            + "  ".join(
                f"{c} {v['ms']:.3f} ({v['over_orig']:.3f}{'' if v['tokens_equal_orig'] else ', tokens !='})"
                for c, v in r.items()
            )
        )


if __name__ == "__main__":
    main()
