"""How many weights of a BF16 .gguf change when converted to F16 and back, per tensor class. Uses sim_lookups.read_gguf_index's layout, repeated here to stand alone.

python bf16_to_f16_loss.py model-bf16.gguf
"""

import struct
import sys

import numpy as np


def read_index(path):
    with open(path, "rb") as f:

        def u(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack("<" + fmt, f.read(n))[0]

        def s():
            return f.read(u("Q")).decode("utf-8", "replace")

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t in sizes:
                f.seek(sizes[t], 1)
            elif t == 8:
                s()
            elif t == 9:
                et, n = u("I"), u("Q")
                if et == 8:
                    for _ in range(n):
                        s()
                else:
                    f.seek(sizes[et] * n, 1)

        assert f.read(4) == b"GGUF"
        u("I")
        nt, nkv = u("Q"), u("Q")
        align = 32
        for _ in range(nkv):
            k = s()
            t = u("I")
            if k == "general.alignment":
                align = u("I")
            else:
                skip(t)
        ts = []
        for _ in range(nt):
            name = s()
            dims = [u("Q") for _ in range(u("I"))]
            ty = u("I")
            ts.append((name, dims, ty, u("Q")))
        return ts, (f.tell() + align - 1) // align * align


def main():
    ts, base = read_index(sys.argv[1])
    total = changed = zeroed = sub = 0
    worst = 0.0
    with open(sys.argv[1], "rb") as f:
        for name, dims, ty, off in ts:
            if ty != 30:
                continue
            n = int(np.prod(dims))
            f.seek(base + off)
            raw = np.fromfile(f, dtype="<u2", count=n)
            v = np.frombuffer((raw.astype(np.uint32) << 16).tobytes(), dtype="<f4")
            with np.errstate(over="ignore", under="ignore"):
                back = v.astype(np.float16).astype(np.float32)
            diff = back != v
            total += n
            changed += int(diff.sum())
            zeroed += int(((back == 0) & (v != 0)).sum())
            sub += int(((np.abs(v) < 2.0**-14) & (v != 0)).sum())
            if diff.any():
                worst = max(worst, float(np.abs(v[diff]).max()))
    print(
        f"{total} BF16 weights; below 2^-14: {sub}; changed by F16: {changed} ({100 * changed / total:.6f}%); of those to zero: {zeroed}; largest magnitude changed: {worst:.3e}"
    )


if __name__ == "__main__":
    main()
