"""Where the outputs of mmvq and mmq differ, from a kind 1 and a kind 2 dump of the same product (mm_exact.py's format).
Prints: relative L2 of the activations' scales, share of quantized values that differ, and on Q8_0 the sum in double with each path's activations, and with mmq's values under the scale rounded to half.

    python3 mm_scales.py kind1.bin kind2.bin
"""

import sys

import numpy as np

from mm_exact import GGML_TYPE_Q8_0, exact_q8_0, load, rel, scales_and_quants


def main():
    v, q = load(sys.argv[1]), load(sys.argv[2])
    assert v["kind"] == 1 and q["kind"] == 2
    nk = v["ncols"] // 32
    assert v["x"] == q["x"], "not the same weights"
    dv, qv = scales_and_quants(v, nk)
    dq, qq = scales_and_quants(q, nk)
    ok = dv != 0
    print(f"type {v['ty']}, {v['nrows']} rows, {nk} K blocks, {v['ncd']} columns")
    print(f"output, kernels: relative L2 {rel(q['dst'], v['dst']):.3e}")
    print(
        f"scales: relative L2 {rel(dq[ok], dv[ok]):.3e}, largest relative {np.abs(dq[ok] / dv[ok] - 1).max():.3e}, largest with mmq's rounded to half {np.abs(dq[ok].astype(np.float16).astype(np.float64) / dv[ok] - 1).max():.3e}"
    )
    print(f"quantized values that differ: {(qq != qv).mean():.3e}")
    if v["ty"] != GGML_TYPE_Q8_0:
        print("SKIP sums: only Q8_0 has an exact sum here")
        return
    ev, eq = exact_q8_0(v), exact_q8_0(q)
    print(f"sums in double, each path's activations: relative L2 {rel(eq, ev):.3e}")
    half = q.copy()
    half["_dy"] = dq.astype(np.float16).astype(np.float64)
    # mmq's values, with the scale as half
    x = np.frombuffer(q["x"], dtype=np.uint8).reshape(q["nrows"], q["stride"], 34)
    dx = (
        np.frombuffer(x[:, :nk, :2].tobytes(), dtype="<f2")
        .astype(np.float64)
        .reshape(q["nrows"], nk)
    )
    qx = x[:, :nk, 2:].view(np.int8).astype(np.int64)
    out = np.empty((q["ncd"], q["nrows"]))
    for c in range(q["ncd"]):
        out[c] = (
            dx * half["_dy"][c][None, :] * np.einsum("rki,ki->rk", qx, qq[c])
        ).sum(axis=1)
    print(
        f"mmq's values with the scale as half, against mmvq's sum: relative L2 {rel(out, ev):.3e}"
    )


if __name__ == "__main__":
    main()
