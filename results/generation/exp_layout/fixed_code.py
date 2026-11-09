"""Size of fixed-length exponent codes with an escape, from a BF16 GGUF: k bits per weight index the 2^k - 1 most frequent
exponents of each tensor, the last code escapes to a raw 8-bit exponent stored apart. Bytes against BF16, all 2-D BF16
tensors. python fixed_code.py FILE-bf16.gguf"""

import sys

import numpy as np
from gguf import GGUFReader


def main():
    r = GGUFReader(sys.argv[1])
    bf16 = 0
    size = {k: 0.0 for k in (2, 3, 4)}
    ent = 0.0
    for t in r.tensors:
        if t.tensor_type.name != "BF16" or len(t.shape) < 2:
            continue
        e = (np.asarray(t.data).view(np.uint16).reshape(-1) >> 7) & 0xFF
        c = np.bincount(e, minlength=256).astype(np.float64)
        n = c.sum()
        bf16 += 2 * n
        p = c[c > 0] / n
        ent += n * (
            8 - (p * np.log2(p)).sum()
        )  # sign + mantissa 8 bits, exponent at its entropy
        top = np.sort(c)[::-1]
        for k in size:
            esc = 1 - top[: 2**k - 1].sum() / n
            size[k] += n * (8 + k + 8 * esc) / 8
    print(
        f"{sys.argv[1].split('/')[-1]}: entropy bound {ent / 8 / bf16:.4f} of BF16; "
        + "; ".join(f"{k}-bit code + escape {size[k] / bf16:.4f}" for k in size)
    )


if __name__ == "__main__":
    main()
