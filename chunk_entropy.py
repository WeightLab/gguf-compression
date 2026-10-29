"""Hypothesis L (PREDICTIONS.md, 2026-10-29): order-0 entropy of q per tensor against the same summed over
chunks of CHUNK values (zstd's literal blocks are at most 128 KiB), per file, in points of the file.

    python chunk_entropy.py FILE.gguf > results/zstd_fields/X_chunk_entropy.txt
"""

import os
import sys

import numpy as np

import gguf_read
import kquants
from gguf_pack import SPEC
from kq_measure import ALPHABET, trit_groups

CHUNK = 131072


def entropy_bits(v, A):
    c = np.bincount(v, minlength=A)
    p = c[c > 0] / v.size
    return float(-(c[c > 0] * np.log2(p)).sum())


def main():
    path = sys.argv[1]
    g = gguf_read.read(path)
    size = os.path.getsize(path)
    t_bits = c_bits = c_tables = 0.0
    n_all = 0
    for t in g["tensors"]:
        kind = t["type_name"]
        if kind not in SPEC:
            continue
        _raw, f = kquants.read_tensor(path, t)
        q = f["q"].reshape(-1)
        if kind == "TQ2_0":
            q, _ = trit_groups(q)
        A = ALPHABET[kind]
        t_bits += entropy_bits(q, A)
        for c0 in range(0, q.size, CHUNK):
            c_bits += entropy_bits(q[c0 : c0 + CHUNK], A)
            c_tables += 5 * A
        n_all += q.size
    pts = lambda bits: 100 * bits / 8 / size
    print(f"{os.path.basename(path)}: {n_all} q symbols, chunks of {CHUNK}")
    print(f"per-tensor entropy {t_bits:.0f} bits = {pts(t_bits):.4f} points of the file")
    print(f"chunk entropy {c_bits:.0f} bits = {pts(c_bits):.4f} points; lower by {pts(t_bits - c_bits):.4f} points")
    print(f"chunk tables (5 bits x alphabet per chunk) {c_tables:.0f} bits = {pts(c_tables):.4f} points")
    print(f"chunk entropy + tables lower than per-tensor entropy by {pts(t_bits - c_bits - c_tables):.4f} points")


if __name__ == "__main__":
    main()
