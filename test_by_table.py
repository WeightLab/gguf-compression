"""Tests of results/generation/by_table.py (section 82) on synthetic files.

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- `profile` takes the token count from any node line, not only the output's (the last line read wins: a layer
  node's n, 28x too many): test_profile fails.
- models' ratio as the ratio of the medians: test_models_ratio fails.
- share_of_diff over the nw4 total instead of the difference: test_profile fails.
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "results" / "generation"))
import by_table as bt


def _out(d: Path, name: str, ms: float) -> None:
    (d / name).write_text(
        "round 0 gen n=128 total_ms 1 median_token_ms 99.0\n"
        f"round 1 gen n=128 total_ms 1 median_token_ms {ms} llama_decode_median 1\n"
    )


def test_models_ratio(tmp_path):
    # nw1 [10, 30, 30], nw4 [20, 20, 60] -> per-round 0.5, 1.5, 0.5 -> 0.5 (ratio of medians 1.5)
    for r, (a, b) in enumerate([(10, 20), (30, 20), (30, 60)], start=1):
        _out(tmp_path, f"q15_q6_nw1_r{r}.out", a)
        _out(tmp_path, f"q15_q6_nw4_r{r}.out", b)
        _out(tmp_path, f"q15_q6_nw4sk0_r{r}.out", b * 0.9)
    m = bt.models(tmp_path)["q15_q6"]
    assert m["nw1/nw4"] == pytest.approx(0.5)
    assert m["sk0/nw4"] == pytest.approx(0.9)


def _prof(d: Path, cfg: str, gate_us: int, out_us: int) -> None:
    lines = [  # the output node first, so a count taken from any later line is a layer node's
        f"PROF gen1 node MUL_MAT result_output fused1 src0=q6_K 1536x151936 rows1=1  n=128 us={out_us}",
        f"PROF gen1 node MUL_MAT Kcur fused2 src0=q6_K 1536x256 rows1=1  n=3584 us={out_us}",
        f"PROF gen1 node MUL_MAT ffn_gate fused3 src0=q6_K 1536x8960 rows1=1  n=3584 us={gate_us}",
    ]
    with gzip.open(d / f"prof_q15_q6_{cfg}.err.gz", "wt") as f:
        f.write("\n".join(lines) + "\n")


def test_profile(tmp_path):
    # per token (128 tokens): nw1 gate 1000, others 100+100; nw4 gate 1384, others 100+164 -> diff 448, gate 384 of it
    _prof(tmp_path, "nw1", 128000, 12800)
    _prof(tmp_path, "nw4", 177152, 12800)
    (tmp_path / "prof_q15_q6_nw4.err.gz").unlink()
    with gzip.open(tmp_path / "prof_q15_q6_nw4.err.gz", "wt") as f:
        f.write(
            "PROF gen1 node MUL_MAT result_output fused1 src0=q6_K 1536x151936 rows1=1  n=128 us=20992\n"
            "PROF gen1 node MUL_MAT Kcur fused2 src0=q6_K 1536x256 rows1=1  n=3584 us=12800\n"
            "PROF gen1 node MUL_MAT ffn_gate fused3 src0=q6_K 1536x8960 rows1=1  n=3584 us=177152\n"
        )
    _prof(tmp_path, "nw4sk0", 150000, 12800)
    p = bt.profiles(tmp_path)["q15_q6"]
    g = p["nodes"]["ffn_gate"]
    assert g["nw1"] == pytest.approx(1000.0) and g["nw4"] == pytest.approx(1384.0)
    assert g["share_of_diff"] == pytest.approx(384 / 448)
    assert p["total_us_per_token"]["nw1"] == pytest.approx(1200.0)
