"""Compares the dumps of LLAMA_MMQ_DUMP and LLAMA_MMVQ_DUMPC from several builds: same inputs, and output in relative L2 norm; on Q8_0 also against the sum in double on the host.

    python3 mm_exact.py reference.bin other.bin ...

Exits 1 if inputs differ, or if the first file does not hold Q8_0 and "--need-exact" is given.
"""

import struct
import sys

import numpy as np

GGML_TYPE_Q8_0 = 8  # enum ggml_type, ggml/include/ggml.h
BLOCK_Q8_0 = 34  # half d, int8 qs[32]
BLOCK_Q8_1 = 36  # half d, half s, int8 qs[32]
BLOCK_Q8_1_MMQ = 144  # float d4[4], int8 qs[128]


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    kind, ty, nrows, ncols, stride, ncd, scy, scd = struct.unpack("<8I", b[:32])
    nx = len(b) - 32
    if kind == 1:
        ny = ncd * scy * BLOCK_Q8_1
    elif kind == 2:
        ny = ncd * scy * BLOCK_Q8_1_MMQ // 128
    else:
        raise ValueError(f"{path}: kind {kind}")
    nd = ncd * scd * 4
    nx -= ny + nd
    return {
        "kind": kind,
        "ty": ty,
        "nrows": nrows,
        "ncols": ncols,
        "stride": stride,
        "ncd": ncd,
        "scy": scy,
        "scd": scd,
        "x": b[32 : 32 + nx],
        "y": b[32 + nx : 32 + nx + ny],
        "dst": np.frombuffer(b[32 + nx + ny :], dtype="<f4")
        .reshape(ncd, scd)[:, :nrows]
        .astype(np.float64),
    }


def half(a):
    return np.frombuffer(a.tobytes(), dtype="<f2").astype(np.float64)


def scales_and_quants(d, nk):
    """Activations as (columns, K blocks) of scales and (columns, K blocks, 32) of int8."""
    if d["kind"] == 1:
        y = np.frombuffer(d["y"], dtype=np.uint8).reshape(
            d["ncd"], d["scy"], BLOCK_Q8_1
        )
        dy = half(y[:, :nk, :2]).reshape(d["ncd"], nk)
        return dy, y[:, :nk, 4:].view(np.int8).astype(np.int64)
    # mmq: block k128*ncd + column, each with 4 float scales and 128 values
    n128 = d["scy"] // 128
    y = np.frombuffer(d["y"], dtype=np.uint8).reshape(n128, d["ncd"], BLOCK_Q8_1_MMQ)
    d4 = np.frombuffer(y[:, :, :16].tobytes(), dtype="<f4").reshape(n128, d["ncd"], 4)
    qs = y[:, :, 16:].view(np.int8).astype(np.int64)
    dy = d4.transpose(1, 0, 2).reshape(d["ncd"], n128 * 4)[:, :nk].astype(np.float64)
    qq = qs.transpose(1, 0, 2).reshape(d["ncd"], n128 * 4, 32)[:, :nk]
    return dy, qq


def exact_q8_0(d):
    """Sum over K blocks of d_x * d_y * integer dot, in double, computed one output column at a time."""
    nk = d["ncols"] // 32
    x = np.frombuffer(d["x"], dtype=np.uint8).reshape(
        d["nrows"], d["stride"], BLOCK_Q8_0
    )
    dx = half(x[:, :nk, :2]).reshape(d["nrows"], nk)
    qx = x[:, :nk, 2:].view(np.int8).astype(np.int64)
    dy, qy = scales_and_quants(d, nk)
    out = np.empty((d["ncd"], d["nrows"]))
    for c in range(d["ncd"]):
        dots = np.einsum("rki,ki->rk", qx, qy[c])
        out[c] = (dx * dy[c][None, :] * dots).sum(axis=1)
    return out


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    args = sys.argv[1:]
    need = "--need-exact" in args
    paths = [a for a in args if a != "--need-exact"]
    ds = [load(p) for p in paths]
    ref = ds[0]
    rc = 0
    print(
        f"kind {ref['kind']}, type {ref['ty']}, {ref['nrows']} rows, {ref['ncols']} columns of x, {ref['ncd']} output columns, output norm {np.linalg.norm(ref['dst']):.6g}"
    )
    if ref["ty"] != GGML_TYPE_Q8_0:
        print("SKIP exact sum: only Q8_0 has one here")
        rc |= need
    for p, d in zip(paths, ds, strict=True):
        same = d["ty"] == ref["ty"] and d["x"] == ref["x"] and d["y"] == ref["y"]
        line = f"{p.split('/')[-1]}: inputs same {same}, relative L2 to first {rel(d['dst'], ref['dst']):.3e}, largest |difference| {np.abs(d['dst'] - ref['dst']).max():.3e}"
        if d["ty"] == GGML_TYPE_Q8_0:
            line += f", relative L2 to exact {rel(d['dst'], exact_q8_0(d)):.3e}"
        print(line)
        rc |= not same
    return rc


if __name__ == "__main__":
    sys.exit(main())
