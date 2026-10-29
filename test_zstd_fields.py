"""Tests of zstd_fields: the bytes given to zstd hold every bit of each tensor (they pack back to the
file's bytes), and the totals add up. Run: python -m pytest test_zstd_fields.py -q"""

import json
import os
import subprocess
import sys

import numpy as np

import gguf_read
import kquants
import zstd_fields as zf
from gguf_pack import GROUP, SPEC
from test_gguf_pack import tiny_gguf


def test_field_bytes_hold_every_bit(tmp_path):
    src = tmp_path / "t.gguf"
    tiny_gguf(src, np.random.default_rng(2))
    g = gguf_read.read(str(src))
    for t in [t for t in g["tensors"] if t["type_name"] in SPEC]:
        kind = t["type_name"]
        raw, fields = kquants.read_tensor(str(src), t)
        back = {}
        for name, (per, dtype) in SPEC[kind].items():
            b = np.frombuffer(zf.field_bytes(kind, name, fields), np.uint8)
            if kind == "TQ2_0" and name == "q":
                d = (b.astype(np.uint16)[:, None] // (3 ** np.arange(GROUP, dtype=np.uint16))) % 3
                v = d.astype(np.uint8).reshape(-1)[: fields["q"].size]
            else:
                v = b.view(dtype)
            back[name] = v.reshape(fields[name].shape)
        assert np.asarray(kquants.PACK[kind](back)).tobytes() == raw.tobytes(), kind


def test_totals(tmp_path):
    src, out = tmp_path / "t.gguf", tmp_path / "r.json"
    tiny_gguf(src, np.random.default_rng(3))
    subprocess.run(
        [sys.executable, "zstd_fields.py", str(src), "--levels", "3", "--out", str(out)],
        check=True,
        capture_output=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    r = json.loads(out.read_text())
    lv = r["level3"]
    assert lv["Z1_bytes"] == lv["header_out"] + r["raw_rest_bytes"] + sum(
        v["out"] + 8 for v in lv["Z1_streams"].values()
    )
    g = gguf_read.read(str(src))
    q = [t for t in g["tensors"] if t["type_name"] in SPEC]
    assert r["raw_rest_bytes"] == os.path.getsize(src) - g["data_start"] - sum(t["nbytes"] for t in q)
    assert lv["Z2_streams"] == sum(len(SPEC[t["type_name"]]) for t in q)
    header = src.read_bytes()[: g["data_start"]]
    want = subprocess.run(["zstd", "-T0", "-3", "-c", "-q"], input=header, capture_output=True, check=True).stdout
    assert lv["header_out"] == len(want)
