"""Tests of results/generation/ca_table.py (section 84) on synthetic files.

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- choose by the arithmetic mean of time / orig instead of the geometric: test_choose fails.
- choose ignoring `valid`: test_choose fails.
- log_ok without the fusion field (a plain launch passes in glu mode): test_bench_checks fails.
- same_bytes_as_r1 against orig instead of w<W>r1: test_bench_checks fails.
- defines with warps and rows swapped: test_defines fails.
- models' ratio as the ratio of the medians: test_models fails.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "results" / "generation"))
import ca_table as ct


def _rec(d, lib, t, mode, k, n, r, us, fnv="aa", rel=5e-3, log=None):
    stem = d / f"ca_{lib}_{t}_{mode}_K{k}_N{n}_r{r}"
    stem.with_suffix(".json").write_text(
        json.dumps({"us_median": us, "rel_l2": rel, "out_fnv": fnv}) + "\n"
    )
    m = ct.VARIANT.match(lib)
    if log is None and m:
        log = (int(m.group(1)) * 32, int(m.group(2)), int(mode == "glu"))
    if log:
        stem.with_suffix(".err").write_text(
            f"x\nMMVQ {t} ncols {k} nrows {n}: threads {log[0]}, rows per block {log[1]}, small_k 0, "
            f"fused {log[2]}, blocks 9\n"
        )


def test_bench_checks(tmp_path):
    for r in (1, 2, 3):
        _rec(tmp_path, "orig", "q4_K", "glu", 2048, 6144, r, 10.0, fnv="o")
        _rec(tmp_path, "w1r1", "q4_K", "glu", 2048, 6144, r, 9.0, fnv="b")
        _rec(tmp_path, "w1r2", "q4_K", "glu", 2048, 6144, r, 8.0, fnv="b")
        _rec(
            tmp_path, "w1r4", "q4_K", "glu", 2048, 6144, r, 7.0, fnv="o"
        )  # differs from w1r1
        _rec(
            tmp_path, "w2r1", "q4_K", "glu", 2048, 6144, r, 7.5, fnv="c", log=(64, 1, 0)
        )  # launched unfused
        _rec(tmp_path, "w2r2", "q4_K", "glu", 2048, 6144, r, 7.5, fnv="d", rel=0.5)
    row = ct.bench(tmp_path)["q4_K_glu_K2048_N6144"]["libs"]
    assert row["w1r1"]["valid"] and row["w1r2"]["valid"]
    assert row["w1r2"]["over_orig"] == pytest.approx(0.8)
    assert not row["w1r4"]["valid"] and row["w1r4"]["same_bytes_as_r1"] is False
    assert not row["w2r1"]["valid"] and not row["w2r1"]["log_ok"]
    assert not row["w2r2"]["valid"]


def test_choose(tmp_path):
    # two plain shapes; w1r2: 0.5 and 1.6 (geometric 0.894, arithmetic 1.05); w1r4: 0.95 and 0.95 (0.95 both);
    # w2r1 is fastest but invalid on the second shape
    for r in (1, 2, 3):
        for k, (a, b, c) in ((1536, (5.0, 9.5, 1.0)), (2048, (16.0, 9.5, 1.0))):
            _rec(tmp_path, "orig", "q6_K", "plain", k, 4096, r, 10.0, fnv="o")
            _rec(tmp_path, "w1r1", "q6_K", "plain", k, 4096, r, 10.0, fnv="b")
            _rec(tmp_path, "w1r2", "q6_K", "plain", k, 4096, r, a, fnv="b")
            _rec(tmp_path, "w1r4", "q6_K", "plain", k, 4096, r, b, fnv="b")
            _rec(
                tmp_path,
                "w2r1",
                "q6_K",
                "plain",
                k,
                4096,
                r,
                c,
                fnv="c",
                rel=0.5 if k == 2048 else 5e-3,
            )
    ch = ct.choose(ct.bench(tmp_path))
    lib, g = ch["q6_K"]["plain"]
    assert lib == "w1r2" and g == pytest.approx((0.5 * 1.6) ** 0.5)


def _eval(expr: str, t: str) -> int:
    """Evaluate a nested `((t) == NAME ? v : rest)` expression for type t."""
    while True:
        m = re.fullmatch(r"\(\(t\) == (\w+) \? (\d+) : (.*)\)", expr)
        if not m:
            return int(expr)
        if m.group(1) == ct.GGML[t]:
            return int(m.group(2))
        expr = m.group(3)


def test_defines():
    ch = {
        "q4_K": {"plain": ("w1r4", 0.8), "glu": ("w2r2", 0.9)},
        "q8_0": {"plain": ("w4r2", 0.9)},
    }
    lines = dict(
        re.match(r"#define (\w+)\(t\) (.*)", line).groups()
        for line in ct.defines(ch).splitlines()
    )
    assert [
        _eval(lines[m], "q4_K")
        for m in ("GQZ_CA_UW", "GQZ_CA_UR", "GQZ_CA_FW", "GQZ_CA_FR")
    ] == [1, 4, 2, 2]
    assert [
        _eval(lines[m], "q8_0")
        for m in ("GQZ_CA_UW", "GQZ_CA_UR", "GQZ_CA_FW", "GQZ_CA_FR")
    ] == [4, 2, 0, 0]
    assert [_eval(lines[m], "q6_K") for m in lines] == [0, 0, 0, 0]


def _out(d: Path, name: str, ms: float, tokens: str) -> None:
    (d / name).write_text(
        f"round 1 gen n=128 total_ms 1 median_token_ms {ms}\n{tokens}\n"
    )


def test_models(tmp_path):
    # orig [10, 30, 30]; rule [5, 45, 15] -> per round 0.5, 1.5, 0.5 -> 0.5 (ratio of medians 0.5 too);
    # w2r2 [20, 20, 60] -> 2, 0.667, 2 -> 2 (ratio of medians 0.667)
    for r, o in enumerate([10, 30, 30], start=1):
        _out(tmp_path, f"g2_q4km_orig_r{r}.out", o, "tokens 1 2")
        _out(tmp_path, f"g2_q4km_rule_r{r}.out", [5, 45, 15][r - 1], "tokens 1 2")
        _out(
            tmp_path,
            f"g2_q4km_w2r2_r{r}.out",
            [20, 20, 60][r - 1],
            "tokens 1 3" if r == 2 else "tokens 1 2",
        )
    m = ct.models(tmp_path)["g2_q4km"]
    assert (
        m["rule"]["over_orig"] == pytest.approx(0.5) and m["rule"]["tokens_equal_orig"]
    )
    assert (
        m["w2r2"]["over_orig"] == pytest.approx(2.0)
        and not m["w2r2"]["tokens_equal_orig"]
    )
