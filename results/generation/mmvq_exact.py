"""Compares the dumps of LLAMA_MMVQ_DUMP from several builds: same inputs, and output in relative L2 norm; on Q8_0 also against the sum in double on the host.

    python3 mmvq_exact.py default.bin other.bin ...

Exits 1 if inputs differ. The first file is the reference for the comparison between builds.
"""

import struct
import sys

import numpy as np

GGML_TYPE_Q8_0 = 8  # enum ggml_type, ggml/include/ggml.h


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    ty, nrows, ncols, stride, _ = struct.unpack("<5I", b[:20])
    ny = ncols // 32 * 36
    nd = nrows * 4
    x = b[20 : len(b) - ny - nd]
    return {
        "ty": ty,
        "nrows": nrows,
        "ncols": ncols,
        "stride": stride,
        "x": x,
        "y": b[len(b) - ny - nd : len(b) - nd],
        "dst": np.frombuffer(b[len(b) - nd :], dtype="<f4"),
    }


def half(a):
    return np.frombuffer(a.tobytes(), dtype="<f2").astype(np.float64)


def exact_q8_0(d):
    """Sum over K blocks of d_x * d_y * integer dot, in double. One K block is 32 weights, as is one block of the activation."""
    nk = d["ncols"] // 32
    x = np.frombuffer(d["x"], dtype=np.uint8).reshape(d["nrows"], d["stride"], 34)
    y = np.frombuffer(d["y"], dtype=np.uint8).reshape(nk, 36)
    dx = half(x[:, :, :2]).reshape(d["nrows"], nk)
    qx = x[:, :, 2:].view(np.int8).astype(np.int64)
    dy = half(y[:, :2])
    qy = y[:, 4:].view(np.int8).astype(np.int64)
    dots = np.einsum("rki,ki->rk", qx, qy)
    return (dx * dy[None, :] * dots).sum(axis=1)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ds = [load(p) for p in sys.argv[1:]]
    ref = ds[0]
    rc = 0
    print(
        f"type {ref['ty']}, {ref['nrows']} rows, {ref['ncols']} columns, output norm {np.linalg.norm(ref['dst']):.6g}"
    )
    if ref["ty"] != GGML_TYPE_Q8_0:
        print("SKIP exact sum: only Q8_0 has one here")
    for p, d in zip(sys.argv[1:], ds, strict=True):
        same = d["ty"] == ref["ty"] and d["x"] == ref["x"] and d["y"] == ref["y"]
        line = f"{p.split('/')[-1]}: inputs same {same}, relative L2 to first {rel(d['dst'], ref['dst']):.3e}, largest |difference| {np.abs(d['dst'] - ref['dst']).max():.3e}"
        if d["ty"] == GGML_TYPE_Q8_0:
            truth = exact_q8_0(d)
            line += f", relative L2 to exact {float(np.linalg.norm(d['dst'] - truth) / np.linalg.norm(truth)):.3e}"
        print(line)
        rc |= not same
    return rc


if __name__ == "__main__":
    sys.exit(main())
