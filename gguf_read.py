"""A minimal GGUF reader, written from the format description (ggml's docs/gguf.md):
header, metadata, tensor table, and where each tensor's bytes are. No llama.cpp code.

    python gguf_read.py FILE.gguf            # prints the layout
    python gguf_read.py FILE.gguf --block NAME   # dumps the first Q8_0 block of a tensor

Q8_0 (ggml type 8): blocks of 32 weights, each block an FP16 scale d then 32 int8
values q; a weight is d * q. 34 bytes per 32 weights = 8.5 bits per weight.
"""

import os
import struct
import sys

import numpy as np

GGML = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    # read for their size only (gguf_pack stores them raw): ggml's block_q4_1 (d, m, 16 bytes), block_q5_0 (d, 4 bytes
    # of high bits, 16), block_q5_1 (d, m, 4, 16), block_q2_K (16 + 64 + d + dmin), block_q3_K (32 + 64 + 12 + d);
    # added 2026-11-13 for DeepSeek-Coder-V2-Lite's Q4_K_M, whose Q5_0 tensors stopped the reader (section 92)
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    # block_q8_K: float d, 256 int8, 16 int16 sums (ggml-common.h); I8/I16/I32 one value each (ggml.c type_traits);
    # added 2026-11-14 (autotune's reader named them, this one raised)
    15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}
# (name, weights per block, bytes per block); only the types this study needs.

VT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt):
        s = struct.calcsize(fmt)
        return struct.unpack(fmt, self.f.read(s))[0]

    def string(self):
        n = self.unpack("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, t):
        if t in VT:
            return self.unpack(VT[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.unpack("<I"), self.unpack("<Q")
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown metadata value type {t}")


def read(path):
    with open(path, "rb") as f:
        return _read(Reader(f))


def _read(r):
    path = r.f.name
    magic = r.f.read(4)
    if magic != b"GGUF":
        raise ValueError(f"{path}: not GGUF (magic {magic!r})")
    version, n_tensors, n_kv = r.unpack("<I"), r.unpack("<Q"), r.unpack("<Q")
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = r.value(r.unpack("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        ndims = r.unpack("<I")
        dims = [r.unpack("<Q") for _ in range(ndims)]
        t, off = r.unpack("<I"), r.unpack("<Q")
        tensors.append({"name": name, "dims": dims, "type": t, "offset": off})
    align = meta.get("general.alignment", 32)
    here = r.f.tell()
    data_start = (here + align - 1) // align * align
    for t in tensors:
        if t["type"] not in GGML:
            raise ValueError(f"{t['name']}: ggml type {t['type']} not handled here")
        name, per_block, bytes_per_block = GGML[t["type"]]
        n = int(np.prod(t["dims"]))
        if n % per_block:
            raise ValueError(f"{t['name']}: {n} weights not a multiple of {per_block}")
        t.update(type_name=name, n=n, nbytes=n // per_block * bytes_per_block, abs_offset=data_start + t["offset"])
    return {"version": version, "meta": meta, "tensors": tensors, "data_start": data_start, "header_bytes": here}


def q8_blocks(path, t):
    """(scales as float16 [nb], q as int8 [nb, 32]) of a Q8_0 tensor, read from the file."""
    raw = np.fromfile(path, dtype=np.uint8, count=t["nbytes"], offset=t["abs_offset"]).reshape(-1, 34)
    return raw[:, :2].copy().view(np.float16).reshape(-1), raw[:, 2:].copy().view(np.int8)


def main():
    path = sys.argv[1]
    g = read(path)
    m = g["meta"]
    print(
        f"GGUF v{g['version']}, {len(g['tensors'])} tensors, {len(m)} metadata keys, "
        f"header {g['header_bytes']} bytes, data from byte {g['data_start']}"
    )
    for k in sorted(m):
        v = m[k]
        if isinstance(v, list):
            v = f"[{len(v)} items]"
        print(f"  {k} = {v}")
    by_type = {}
    for t in g["tensors"]:
        by_type.setdefault(t["type_name"], [0, 0, 0])
        by_type[t["type_name"]][0] += 1
        by_type[t["type_name"]][1] += t["n"]
        by_type[t["type_name"]][2] += t["nbytes"]
    print("tensors by type: count, weights, bytes")
    for k, (c, n, b) in by_type.items():
        print(f"  {k:5s} {c:4d} {n:14,d} {b:14,d}  ({8 * b / n:.3f} bits/weight)")
    print("tensor table (name, type, dims, bytes):")
    for t in g["tensors"]:
        print(f"  {t['name']:40s} {t['type_name']:5s} {t['dims']!s:22s} {t['nbytes']:12,d}")
    last = max(g["tensors"], key=lambda t: t["abs_offset"])
    print(f"data ends at byte {last['abs_offset'] + last['nbytes']:,d}; file is {os.path.getsize(path):,d} bytes")
    if "--block" in sys.argv:
        t = next(t for t in g["tensors"] if t["name"] == sys.argv[sys.argv.index("--block") + 1])
        d, q = q8_blocks(path, t)
        print(f"{t['name']} first block: d = {float(d[0])!r} (fp16 bits {d[:1].view(np.uint16)[0]:#06x})")
        print(f"  q = {q[0].tolist()}")
        print(f"  weights d*q = {[round(float(d[0]) * int(x), 6) for x in q[0][:8]]} ...")


if __name__ == "__main__":
    main()
