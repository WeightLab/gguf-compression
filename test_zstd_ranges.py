"""Tests of zstd_ranges: the byte ranges of every type cover its block exactly once, and the stream inputs
add up to the quantized tensors' bytes. Run: python -m pytest test_zstd_ranges.py -q"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import gguf_read
import zstd_ranges as zr
from test_gguf_pack import tiny_gguf


def test_ranges_tile_each_block():
    for kind, r in zr.RANGES.items():
        cover = np.zeros(zr.BLOCK_BYTES[kind], int)
        for s0, s1 in r.values():
            cover[s0:s1] += 1
        assert (cover == 1).all(), kind


def test_inputs_add_up(tmp_path):
    src, out = tmp_path / "t.gguf", tmp_path / "r.json"
    tiny_gguf(src, np.random.default_rng(5))
    subprocess.run(
        [sys.executable, "zstd_ranges.py", str(src), "--levels", "3", "--out", str(out)],
        check=True,
        capture_output=True,
        cwd=Path(__file__).resolve().parent,
    )
    r = json.loads(out.read_text())
    g = gguf_read.read(str(src))
    q = [t for t in g["tensors"] if t["type_name"] in zr.RANGES]
    assert sum(v["in"] for v in r["level3"]["Z3_streams"].values()) == sum(t["nbytes"] for t in q)
    lv = r["level3"]
    assert lv["Z3_bytes"] == lv["header_out"] + r["raw_rest_bytes"] + sum(
        v["out"] + 8 for v in lv["Z3_streams"].values()
    )
