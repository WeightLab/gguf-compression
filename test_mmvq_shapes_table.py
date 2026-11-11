"""Tests of results/generation/mmvq_shapes_table.py (section 81) on synthetic records.

Mutants (each run by hand, each fails a test here):
- S1 of q6_K set to 1 (vdr 1, as upstream once had): test_loop_use fails.
- iterations without the ceiling (b / per): test_loop_use fails.
- r1_4 as the ratio of the medians, not the median of the per-round ratios: test_table_ratio fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "results" / "generation"))
import mmvq_shapes_table as mt


def test_loop_use():
    # Q4_K: 6 blocks of 256 at 4 warps x 2 blocks per warp -> one iteration, 6 of 8 slots
    assert mt.loop_use("q4_K", 1536, 4) == (1, pytest.approx(0.75))
    # Q6_K (vdr 2 here): 9 blocks at 8 per iteration -> 2 iterations, 9 of 16
    assert mt.loop_use("q6_K", 2304, 4) == (2, pytest.approx(0.5625))
    # Q8_0: 64 blocks of 32 at 1 warp x 8 -> 8 full iterations
    assert mt.loop_use("q8_0", 2048, 1) == (8, pytest.approx(1.0))
    assert mt.loop_use("q6_K", 2048, 1) == (4, pytest.approx(1.0))


def _rec(
    d: Path, lib: str, t: str, k: int, n: int, r: int, us: float, rel: float = 1e-3
) -> None:
    (d / f"bx_{lib}_{t}_K{k}_N{n}_r{r}.json").write_text(
        json.dumps({"us_median": us, "rel_l2": rel}) + "\n"
    )


def test_table_ratio(tmp_path):
    # rounds 1-3: nw1 [10, 30, 30], nw4 [20, 20, 60] -> per-round ratios 0.5, 1.5, 0.5 -> median 0.5;
    # the ratio of the medians would be 30 / 20 = 1.5
    for r, (a, b) in enumerate([(10, 20), (30, 20), (30, 60)], start=1):
        _rec(tmp_path, "nw1", "q4_K", 2048, 4096, r, a)
        _rec(tmp_path, "nw2", "q4_K", 2048, 4096, r, b)
        _rec(tmp_path, "nw4", "q4_K", 2048, 4096, r, b)
    rows = mt.table(mt.load(tmp_path))
    row = rows["q4_K_K2048_N4096"]
    assert row["r1_4"] == pytest.approx(0.5)
    assert row["r2_4"] == pytest.approx(1.0)
    assert row["use4"] == pytest.approx(1.0) and row["it1"] == 4


def test_incomplete_round_left_out(tmp_path):
    _rec(tmp_path, "nw1", "q6_K", 1536, 4096, 1, 10)
    _rec(tmp_path, "nw4", "q6_K", 1536, 4096, 1, 20)  # no nw2 in round 1
    assert mt.table(mt.load(tmp_path)) == {}


def test_mutant_check(tmp_path):
    _rec(tmp_path, "mutant", "q8_0", 1536, 4096, 0, 5, rel=0.2)
    _rec(tmp_path, "nw4", "q8_0", 1536, 4096, 0, 5, rel=2e-3)
    c = mt.mutant_check(mt.load(tmp_path))["q8_0_K1536_N4096"]
    assert c["mutant_fails"] and c["nw4_passes"]
