"""Q8_0 (32 weights per block), Q4_K, Q5_K, Q6_K and IQ4_XS (256 per block) blocks split
into their fields and packed back, written from ggml's block layouts (ggml-common.h, dequantize_row_*).

Fields, per block, in weight order:
- Q8_0 (34 bytes per 32 weights): q [32] as q_int8 + 128 in 0..255 (a weight is
  d * (q - 128)), d FP16.
- Q6_K (210 bytes): q [256] in 0..63 (a weight is d * scales[i // 16] * (q - 32)),
  scales [16] int8, d FP16.
- Q4_K (144 bytes): q [256] in 0..15 (a weight is d * scales[i // 32] * q - dmin *
  mins[i // 32]), scales [8] and mins [8] in 0..63, d and dmin FP16.
- Q5_K (176 bytes): as Q4_K with q in 0..31.
- TQ2_0 (66 bytes): q [256] codes 0, 1, 2 for -1, 0, +1 (a weight is d * (q - 1)), d FP16.
- IQ4_XS (136 bytes): q [256] in 0..15, an index into IQ4_LEVELS (a weight is
  d * (scales[i // 32] - 32) * IQ4_LEVELS[q]), scales [8] in 0..63, d FP16.
- F16 (2 bytes per weight): q = exponent and the three lowest mantissa bits, m = sign and the seven high mantissa bits.
- BF16 (2 bytes per weight): q = exponent, m = sign and mantissa.
  Only gguf_pack.py uses these two; they are not in BYTES, so kq_measure.py and kquants_check.py keep skipping them.

unpack(raw) -> dict of arrays; pack(fields) -> raw bytes; pack(unpack(raw)) == raw is the
check that no bit is lost. dequant(fields) gives float32 weights, for comparison with an
independent dequantizer.
"""

import numpy as np

BYTES = {"Q8_0": 34, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "IQ4_XS": 136, "TQ2_0": 66}
IQ4_LEVELS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def unpack_q8_0(raw):
    raw = raw.reshape(-1, 34)
    return {"q": raw[:, 2:] ^ np.uint8(0x80), "d": raw[:, :2].copy().view(np.float16).reshape(-1)}


def pack_q8_0(f):
    out = np.empty((len(f["q"]), 34), np.uint8)
    out[:, :2] = f["d"].reshape(-1, 1).view(np.uint8)
    out[:, 2:] = f["q"] ^ np.uint8(0x80)
    return out


def unpack_tq2_0(raw):
    raw = raw.reshape(-1, 66)
    qs = raw[:, :64]
    q = np.empty((len(raw), 256), np.uint8)
    for j in range(2):  # 32 bytes hold 128 weights: 2 bits l of byte m is weight 128 j + 32 l + m
        b = qs[:, 32 * j : 32 * j + 32]
        for k in range(4):
            q[:, 128 * j + 32 * k : 128 * j + 32 * k + 32] = (b >> (2 * k)) & 3
    return {"q": q, "d": raw[:, 64:66].copy().view(np.float16).reshape(-1)}


def pack_tq2_0(f):
    q = f["q"]
    out = np.zeros((len(q), 66), np.uint8)
    for j in range(2):
        for k in range(4):
            out[:, 32 * j : 32 * j + 32] |= q[:, 128 * j + 32 * k : 128 * j + 32 * k + 32] << (2 * k)
    out[:, 64:66] = f["d"].reshape(-1, 1).view(np.uint8)
    return out


def unpack_f16(raw):
    v = raw.view("<u2")
    return {
        "q": (((v >> 10) & 0x1F) << 3 | (v & 7)).astype(np.uint8),
        "m": ((v >> 15) << 7 | ((v >> 3) & 0x7F)).astype(np.uint8),
    }


def pack_f16(f):
    q, m = f["q"].astype(np.uint16), f["m"].astype(np.uint16)
    return ((m >> 7) << 15 | (q >> 3) << 10 | (m & 0x7F) << 3 | (q & 7)).astype("<u2")


def unpack_bf16(raw):
    v = raw.view("<u2")
    return {"q": ((v >> 7) & 0xFF).astype(np.uint8), "m": ((v >> 15) << 7 | (v & 0x7F)).astype(np.uint8)}


def pack_bf16(f):
    q, m = f["q"].astype(np.uint16), f["m"].astype(np.uint16)
    return ((m >> 7) << 15 | q << 7 | (m & 0x7F)).astype("<u2")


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


def _scales_mins_k4(s):
    """The 8 six-bit scales and mins packed in 12 bytes (Q4_K, Q5_K)."""
    scales = np.empty((len(s), 8), np.uint8)
    mins = np.empty((len(s), 8), np.uint8)
    scales[:, :4] = s[:, 0:4] & 63
    mins[:, :4] = s[:, 4:8] & 63
    scales[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    mins[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return scales, mins


def _pack_scales_mins_k4(sc, mn):
    out = np.empty((len(sc), 12), np.uint8)
    out[:, 0:4] = (sc[:, :4] & 63) | ((sc[:, 4:] >> 4) << 6)
    out[:, 4:8] = (mn[:, :4] & 63) | ((mn[:, 4:] >> 4) << 6)
    out[:, 8:12] = (sc[:, 4:] & 0xF) | ((mn[:, 4:] & 0xF) << 4)
    return out


def unpack_q4k(raw):
    raw = raw.reshape(-1, 144)
    scales, mins = _scales_mins_k4(raw[:, 4:16])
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
    out[:, 4:16] = _pack_scales_mins_k4(sc, mn)
    for c in range(4):
        out[:, 16 + 32 * c : 48 + 32 * c] = q[:, 64 * c : 64 * c + 32] | (q[:, 64 * c + 32 : 64 * c + 64] << 4)
    return out


def unpack_q5k(raw):
    raw = raw.reshape(-1, 176)
    scales, mins = _scales_mins_k4(raw[:, 4:16])
    qh, qs = raw[:, 16:48], raw[:, 48:176]
    q = np.empty((len(raw), 256), np.uint8)
    for c in range(4):  # chunk c: low nibbles + bit 2c of qh, then high nibbles + bit 2c+1
        b = qs[:, 32 * c : 32 * c + 32]
        q[:, 64 * c : 64 * c + 32] = (b & 0xF) | (((qh >> (2 * c)) & 1) << 4)
        q[:, 64 * c + 32 : 64 * c + 64] = (b >> 4) | (((qh >> (2 * c + 1)) & 1) << 4)
    return {
        "q": q,
        "scales": scales,
        "mins": mins,
        "d": raw[:, 0:2].copy().view(np.float16).reshape(-1),
        "dmin": raw[:, 2:4].copy().view(np.float16).reshape(-1),
    }


def pack_q5k(f):
    q = f["q"]
    out = np.empty((len(q), 176), np.uint8)
    out[:, 0:2] = f["d"].reshape(-1, 1).view(np.uint8)
    out[:, 2:4] = f["dmin"].reshape(-1, 1).view(np.uint8)
    out[:, 4:16] = _pack_scales_mins_k4(f["scales"], f["mins"])
    qh = np.zeros((len(q), 32), np.uint8)
    for c in range(4):
        lo, hi = q[:, 64 * c : 64 * c + 32], q[:, 64 * c + 32 : 64 * c + 64]
        out[:, 48 + 32 * c : 80 + 32 * c] = (lo & 0xF) | ((hi & 0xF) << 4)
        qh |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c + 1))
    out[:, 16:48] = qh
    return out


def unpack_iq4xs(raw):
    raw = raw.reshape(-1, 136)
    sh = raw[:, 2:4].copy().view(np.uint16).reshape(-1)
    sl = raw[:, 4:8]
    scales = np.empty((len(raw), 8), np.uint8)
    for ib in range(8):
        scales[:, ib] = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4).astype(np.uint8)
    qs = raw[:, 8:136]
    q = np.empty((len(raw), 256), np.uint8)
    for ib in range(8):  # 32 weights: 16 low nibbles, then 16 high nibbles
        b = qs[:, 16 * ib : 16 * ib + 16]
        q[:, 32 * ib : 32 * ib + 16] = b & 0xF
        q[:, 32 * ib + 16 : 32 * ib + 32] = b >> 4
    return {"q": q, "scales": scales, "d": raw[:, 0:2].copy().view(np.float16).reshape(-1)}


def pack_iq4xs(f):
    q, sc = f["q"], f["scales"]
    out = np.empty((len(q), 136), np.uint8)
    out[:, 0:2] = f["d"].reshape(-1, 1).view(np.uint8)
    sh = np.zeros(len(q), np.uint16)
    for ib in range(8):
        sh |= (sc[:, ib].astype(np.uint16) >> 4) << (2 * ib)
    out[:, 2:4] = sh.reshape(-1, 1).view(np.uint8)
    for k in range(4):
        out[:, 4 + k] = (sc[:, 2 * k] & 0xF) | ((sc[:, 2 * k + 1] & 0xF) << 4)
    for ib in range(8):
        out[:, 8 + 16 * ib : 24 + 16 * ib] = q[:, 32 * ib : 32 * ib + 16] | (q[:, 32 * ib + 16 : 32 * ib + 32] << 4)
    return out


def dequant(kind, f):
    if kind == "Q8_0":
        return (f["d"].astype(np.float32)[:, None] * (f["q"].astype(np.float32) - 128)).reshape(-1)
    if kind == "Q6_K":
        s = f["d"].astype(np.float32)[:, None] * f["scales"].astype(np.float32)
        return (np.repeat(s, 16, axis=1) * (f["q"].astype(np.float32) - 32)).reshape(-1)
    if kind == "TQ2_0":
        return (f["d"].astype(np.float32)[:, None] * (f["q"].astype(np.float32) - 1)).reshape(-1)
    if kind == "IQ4_XS":
        s = f["d"].astype(np.float32)[:, None] * (f["scales"].astype(np.float32) - 32)
        return (np.repeat(s, 32, axis=1) * IQ4_LEVELS[f["q"]]).reshape(-1)
    d = f["d"].astype(np.float32)[:, None]
    dm = f["dmin"].astype(np.float32)[:, None]
    s = np.repeat(d * f["scales"].astype(np.float32), 32, axis=1)
    m = np.repeat(dm * f["mins"].astype(np.float32), 32, axis=1)
    return (s * f["q"].astype(np.float32) - m).reshape(-1)


UNPACK = {
    "Q8_0": unpack_q8_0,
    "Q4_K": unpack_q4k,
    "Q5_K": unpack_q5k,
    "Q6_K": unpack_q6k,
    "IQ4_XS": unpack_iq4xs,
    "TQ2_0": unpack_tq2_0,
    "F16": unpack_f16,
    "BF16": unpack_bf16,
}
PACK = {
    "Q8_0": pack_q8_0,
    "Q4_K": pack_q4k,
    "Q5_K": pack_q5k,
    "Q6_K": pack_q6k,
    "IQ4_XS": pack_iq4xs,
    "TQ2_0": pack_tq2_0,
    "F16": pack_f16,
    "BF16": pack_bf16,
}


def read_tensor(path, t):
    raw = np.fromfile(path, dtype=np.uint8, count=t["nbytes"], offset=t["abs_offset"])
    return raw, UNPACK[t["type_name"]](raw)
