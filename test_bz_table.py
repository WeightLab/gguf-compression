"""Tests of results/generation/bz_table.py (section 83) on synthetic files.

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- BASE maps every library to nw1 (not to the one with the same warps): test_bench fails.
- the per-lib ratio as the ratio of the medians: test_bench fails.
- tokens compared without the round set's size (a config whose rounds disagree passes): test_models fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "results" / "generation"))
import bz_table as zt


def _rec(d: Path, lib: str, r: int, us: float, fnv: str) -> None:
    (d / f"bz_{lib}_q4_K_K2048_N4096_r{r}.json").write_text(
        json.dumps({"us_median": us, "out_fnv": fnv}) + "\n"
    )


def test_bench(tmp_path):
    # nw1 [10, 30, 30]; nw4r4b [5, 45, 15] -> per-round 0.5, 1.5, 0.5 -> 0.5 (ratio of medians 0.5 too, so nw2r2 is
    # the case that separates them: [20, 20, 60] -> 2, 0.667, 2 -> 2; ratio of medians 20 / 30 = 0.667)
    for r, base in enumerate([10, 30, 30], start=1):
        for lib in zt.LIBS:
            us = base
            if lib == "nw4r4b":
                us = [5, 45, 15][r - 1]
            if lib == "nw2r2":
                us = [20, 20, 60][r - 1]
            fnv = {"1": "aaaa", "2": "bbbb", "4": "cccc"}[lib[2]]
            _rec(tmp_path, lib, r, us, fnv)
    row = zt.bench(tmp_path)["q4_K_K2048_N4096"]
    assert row["over_nw1"]["nw4r4b"] == pytest.approx(0.5)
    assert row["over_nw1"]["nw2r2"] == pytest.approx(2.0)
    assert all(row["same_bytes_as_base"].values())


def _out(d: Path, name: str, ms: float, tokens: str) -> None:
    (d / name).write_text(
        f"round 1 gen n=128 total_ms 1 median_token_ms {ms}\n{tokens}\n"
    )


def test_models(tmp_path):
    for r in (1, 2, 3):
        _out(tmp_path, f"q3_q4k_nw1_r{r}.out", 20.0, "tokens 1 2 3")
        _out(tmp_path, f"q3_q4k_nw1r4_r{r}.out", 18.0, "tokens 1 2 3")
        _out(tmp_path, f"q3_q4k_nw2r2_r{r}.out", 19.0, "tokens 1 2 4")
        # rounds disagree: one round equals nw1's tokens, the others do not
        _out(
            tmp_path,
            f"q3_q4k_nw4r4b_r{r}.out",
            17.0,
            "tokens 1 2 3" if r == 1 else "tokens 9",
        )
    m = zt.models(tmp_path)["q3_q4k"]
    assert m["over_nw1"]["nw1r4"] == pytest.approx(0.9)
    assert m["tokens_equal_nw1"] == {
        "nw1": True,
        "nw1r4": True,
        "nw2r2": False,
        "nw4r4b": False,
    }
