"""Tests of results/kv/ka_table.py (section 85) on synthetic files.

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- MEAN_KLD matching any `<word> KLD:` line with the ± optional (the synthetic output prints the maximum first):
  test_quality fails.
- speed ratio as f16 / configuration: test_speed fails.
- fa_fallback read from the .out instead of the .err: test_quality fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "results" / "kv"))
import ka_table as kt

OUT = """====== Perplexity statistics ======
Mean PPL(Q)                   :  10.2 ±   0.9
Mean PPL(Q)/PPL(base)         :   1.004000 ±   0.000752

====== KL divergence statistics ======
Maximum KLD:   0.900000
Mean    KLD:   0.012345 ±   0.000400
Median  KLD:   0.001000

====== Token probability statistics ======
Same top p: 97.250 ± 0.120 %
"""
ERR = (
    "llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  1/1 seqs), "
    "K (q8_0):  119.00 MiB, V (q4_0):   63.00 MiB\n"
    "ggml_cuda_flash_attn_ext_vec: no FlashAttention vector kernel compiled for K/V types q8_0-q4_0, "
    "converting K and V to f16 instead (slow).\n"
)


def test_quality(tmp_path):
    (tmp_path / "kld_q8q4_L1_c4096.out").write_text(OUT)
    (tmp_path / "kld_q8q4_L1_c4096.err").write_text(ERR)
    (tmp_path / "kld_q8norot_L3_c8192.out").write_text(
        OUT.replace("0.012345", "0.002000")
    )
    (tmp_path / "kld_q8norot_L3_c8192.err").write_text(ERR.split("\n")[0] + "\n")
    q = kt.quality(tmp_path)
    r = q["q8q4"]["L1_c4096"]
    assert r["kld"] == pytest.approx(0.012345) and r["kld_pm"] == pytest.approx(0.0004)
    assert r["top"] == pytest.approx(97.25) and r["ppl_ratio"] == pytest.approx(1.004)
    assert r["kv_mib"] == pytest.approx(448.0) and (r["k_type"], r["v_type"]) == (
        "q8_0",
        "q4_0",
    )
    assert r["fa_fallback"] is True
    assert q["q8norot"]["L3_c8192"]["kld"] == pytest.approx(0.002)
    assert q["q8norot"]["L3_c8192"]["fa_fallback"] is False


def _bench(d: Path, cfg: str, pp: float, tg: float) -> None:
    rows = [
        {"n_prompt": 512, "n_gen": 0, "n_depth": 4096, "avg_ts": pp},
        {"n_prompt": 0, "n_gen": 64, "n_depth": 4096, "avg_ts": tg},
    ]
    (d / f"bench_{cfg}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_speed(tmp_path):
    _bench(tmp_path, "f16", 1000.0, 50.0)
    _bench(tmp_path, "q4", 900.0, 40.0)
    s = kt.speed(tmp_path)
    assert s["q4"]["tg64@d4096"]["over_f16"] == pytest.approx(0.8)
    assert s["q4"]["pp512@d4096"]["ts"] == pytest.approx(900.0)
    assert s["f16"]["tg64@d4096"]["over_f16"] == pytest.approx(1.0)
