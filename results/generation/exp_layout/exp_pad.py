"""Exponent words interleaved across each group of 32 blocks, padded to the group's longest block: how much larger would the
exponent stream be in device memory? Reads idx8 GGUF blobs (mixed-precision-quantization's scripts/idx8_gguf.py layout).

    python exp_pad.py FILE-idx8.gguf [MAX_TENSORS]
"""

import struct
import sys

import numpy as np
from gguf import GGUFReader

HEADER = 128
FIELDS = (
    "luts",
    "encoded_exponent",
    "sign_mantissa",
    "idx8_lengths",
    "idx8_superblocks",
    "idx8_escape_blocks",
    "idx8_escape_lengths",
)


def pad8(n):
    return (n + 7) // 8 * 8


def parse(raw):
    v = struct.unpack("<I4QIIQII7QQ", bytes(raw[4:HEADER]))
    minlen, total_bits, sizes = v[6], v[7], v[10:17]
    p, f = HEADER, {}
    for k, n in zip(FIELDS, sizes):
        f[k] = raw[p : p + n]
        p = pad8(p + n)
    return minlen, total_bits, f


def main():
    r = GGUFReader(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    tot = {"exp": 0, "pad": 0, "sm": 0, "all": 0}
    for t in r.tensors:
        if not t.name.endswith(".idx8") or limit <= 0:
            continue
        limit -= 1
        raw = np.asarray(t.data).view(np.uint8)
        minlen, total_bits, f = parse(raw)
        lens = f["idx8_lengths"].astype(np.int64) + minlen
        esc_b = f["idx8_escape_blocks"].view("<u4").astype(np.int64)
        esc_l = f["idx8_escape_lengths"].view("<u4").astype(np.int64)
        lens[f["idx8_lengths"] == 255] = 0
        lens[esc_b] = esc_l
        nb = lens.size
        nbp = (nb + 31) // 32 * 32
        L = np.zeros(nbp, np.int64)
        L[:nb] = lens
        starts = np.concatenate(
            [[0], np.cumsum(L)[:-1]]
        )  # bit position of each block (superblocks hold every 32nd)
        words = (
            (starts & 31) + L + 31
        ) // 32 + 1  # words a thread reads, with the kernel's one-word lookahead
        per_group = words.reshape(-1, 32).max(axis=1)
        pad_words = int(per_group.sum()) * 32
        exp_words = (total_bits + 31) // 32
        tot["exp"] += exp_words * 4
        tot["pad"] += pad_words * 4
        tot["sm"] += f["sign_mantissa"].size
        tot["all"] += raw.size
    print(
        f"{sys.argv[1].split('/')[-1]}: exponent {tot['exp'] / 2**20:.1f} MiB, interleaved and padded {tot['pad'] / 2**20:.1f} MiB "
        f"({tot['pad'] / tot['exp']:.3f}x); whole coded tensors {tot['all'] / 2**20:.1f} MiB -> {(tot['all'] - tot['exp'] + tot['pad']) / 2**20:.1f} MiB "
        f"({(tot['all'] - tot['exp'] + tot['pad']) / tot['all']:.3f}x)"
    )


if __name__ == "__main__":
    main()
