"""Q4_K and Q6_K blocks (ggml k-quants, 256 weights per block) split into their fields
and packed back, written from ggml's block layouts (ggml-common.h, dequantize_row_q*_K).

Fields, per block of 256 weights, in weight order:
- Q6_K (210 bytes): q [256] in 0..63 (a weight is d * scales[i // 16] * (q - 32)),
  scales [16] int8, d FP16.
- Q4_K (144 bytes): q [256] in 0..15 (a weight is d * scales[i // 32] * q - dmin *
  mins[i // 32]), scales [8] and mins [8] in 0..63, d and dmin FP16.

unpack(raw) -> dict of arrays; pack(fields) -> raw bytes; pack(unpack(raw)) == raw is the
check that no bit is lost. dequant(fields) gives float32 weights, for comparison with an
independent dequantizer.
"""

import numpy as np

BYTES = {"Q4_K": 144, "Q6_K": 210}


def unpack_q6k(raw):
    raw = raw.reshape(-1, 210)
    ql, qh = raw[:, :128], raw[:, 128:192]
    q = np.empty((len(raw), 256), np.uint8)
    for h in range(2):  # two halves of 128 weights
        a, b = ql[:, 64 * h : 64 * h + 32], ql[:, 64 * h + 32 : 64 * h + 64]
        hb = qh[:, 32 * h : 32 * h + 32]
        o = 128 * h
        q[:, o : o + 32] = (a & 0xF) | ((hb & 3) << 4)
        q[:, o + 32 : o + 64] = (b & 0xF) | (((hb >> 2) & 3) << 4)
        q[:, o + 64 : o + 96] = (a >> 4) | (((hb >> 4) & 3) << 4)
        q[:, o + 96 : o + 128] = (b >> 4) | (((hb >> 6) & 3) << 4)
    return {
        "q": q,
        "scales": raw[:, 192:208].copy().view(np.int8),
        "d": raw[:, 208:210].copy().view(np.float16).reshape(-1),
    }


def pack_q6k(f):
    q = f["q"]
    out = np.empty((len(q), 210), np.uint8)
    for h in range(2):
        o = 128 * h
        q0, q1, q2, q3 = (q[:, o + 32 * k : o + 32 * k + 32] for k in range(4))
        out[:, 64 * h : 64 * h + 32] = (q0 & 0xF) | ((q2 & 0xF) << 4)
        out[:, 64 * h + 32 : 64 * h + 64] = (q1 & 0xF) | ((q3 & 0xF) << 4)
        out[:, 128 + 32 * h : 160 + 32 * h] = (q0 >> 4) | ((q1 >> 4) << 2) | ((q2 >> 4) << 4) | ((q3 >> 4) << 6)
    out[:, 192:208] = f["scales"].view(np.uint8)
    out[:, 208:210] = f["d"].reshape(-1, 1).view(np.uint8)
    return out


def unpack_q4k(raw):
    raw = raw.reshape(-1, 144)
    s = raw[:, 4:16]
    scales = np.empty((len(raw), 8), np.uint8)
    mins = np.empty((len(raw), 8), np.uint8)
    scales[:, :4] = s[:, 0:4] & 63
    mins[:, :4] = s[:, 4:8] & 63
    scales[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    mins[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    qs = raw[:, 16:144]
    q = np.empty((len(raw), 256), np.uint8)
    for c in range(4):  # four chunks of 64 weights: low nibbles, then high nibbles
        b = qs[:, 32 * c : 32 * c + 32]
        q[:, 64 * c : 64 * c + 32] = b & 0xF
        q[:, 64 * c + 32 : 64 * c + 64] = b >> 4
    return {
        "q": q,
        "scales": scales,
        "mins": mins,
        "d": raw[:, 0:2].copy().view(np.float16).reshape(-1),
        "dmin": raw[:, 2:4].copy().view(np.float16).reshape(-1),
    }


def pack_q4k(f):
    q, sc, mn = f["q"], f["scales"], f["mins"]
    out = np.empty((len(q), 144), np.uint8)
    out[:, 0:2] = f["d"].reshape(-1, 1).view(np.uint8)
    out[:, 2:4] = f["dmin"].reshape(-1, 1).view(np.uint8)
    out[:, 4:8] = (sc[:, :4] & 63) | ((sc[:, 4:] >> 4) << 6)
    out[:, 8:12] = (mn[:, :4] & 63) | ((mn[:, 4:] >> 4) << 6)
    out[:, 12:16] = (sc[:, 4:] & 0xF) | ((mn[:, 4:] & 0xF) << 4)
    for c in range(4):
        out[:, 16 + 32 * c : 48 + 32 * c] = q[:, 64 * c : 64 * c + 32] | (q[:, 64 * c + 32 : 64 * c + 64] << 4)
    return out


def dequant(kind, f):
    if kind == "Q6_K":
        s = f["d"].astype(np.float32)[:, None] * f["scales"].astype(np.float32)
        return (np.repeat(s, 16, axis=1) * (f["q"].astype(np.float32) - 32)).reshape(-1)
    d = f["d"].astype(np.float32)[:, None]
    dm = f["dmin"].astype(np.float32)[:, None]
    s = np.repeat(d * f["scales"].astype(np.float32), 32, axis=1)
    m = np.repeat(dm * f["mins"].astype(np.float32), 32, axis=1)
    return (s * f["q"].astype(np.float32) - m).reshape(-1)


UNPACK = {"Q4_K": unpack_q4k, "Q6_K": unpack_q6k}
PACK = {"Q4_K": pack_q4k, "Q6_K": pack_q6k}


def read_tensor(path, t):
    raw = np.fromfile(path, dtype=np.uint8, count=t["nbytes"], offset=t["abs_offset"])
    return raw, UNPACK[t["type_name"]](raw)
