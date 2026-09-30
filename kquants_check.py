"""Checks kquants.py on real files, against ground truth:
- every Q4_K/Q6_K tensor: pack(unpack(raw)) equals the file's bytes (no bit lost);
- every tensor, first 4096 blocks: dequant() equals the dequantizer of the `gguf` package
  (gguf-py, from llama.cpp; an independent implementation), max |difference| reported.
Exit 1 on any mismatch.

    python kquants_check.py FILE.gguf [FILE.gguf ...]
"""

import importlib.metadata
import sys

import gguf
import numpy as np

import gguf_read
import kquants

if len(sys.argv) < 2:
    sys.exit("usage: python kquants_check.py FILE.gguf [FILE.gguf ...] (no file: nothing checked)")
bad = 0
print("gguf package", importlib.metadata.version("gguf"))
for path in sys.argv[1:]:
    g = gguf_read.read(path)
    n = worst = 0
    bad_before = bad
    for t in g["tensors"]:
        kind = t["type_name"]
        if kind not in kquants.BYTES:
            continue
        raw, f = kquants.read_tensor(path, t)
        same = np.array_equal(kquants.PACK[kind](f).reshape(-1), raw)
        nb = min(4096, len(f["q"]))
        mine = kquants.dequant(kind, {k: v[:nb] for k, v in f.items()})
        ref = gguf.quants.dequantize(raw[: nb * kquants.BYTES[kind]], gguf.GGMLQuantizationType[kind]).reshape(-1)
        diff = float(np.abs(mine - ref).max())
        ok = same and diff == 0.0
        bad += not ok
        n += 1
        worst = max(worst, diff)
        if not ok:
            print(f"MISMATCH {t['name']} {kind}: repack equal {same}, max |dequant diff| {diff}")
    if n == 0:
        bad += 1
        print(f"FAIL {path}: no tensor of a handled type")
    print(
        f"{path.split('/')[-1]}: {n} k-quant tensors, repack equal and dequant max |diff| {worst}: {'PASS' if bad == bad_before else 'FAIL'}"
    )
sys.exit(1 if bad else 0)
