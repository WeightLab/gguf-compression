"""Tests of ternary_split: the roundtrip on random trits, its failure on a corrupted stream,
and the sizes, entropies, byte codes and the coded-both summary against hand counts (the last
three added 2026-10-28 after a review found 5 of 6 mutants surviving; mutants_ternary.py).
Run: python -m pytest test_ternary_split.py -q"""

import math

import numpy as np

import ternary_split as ts


def random_trits(n, p0, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(
        np.array([0, 1, 2], np.uint8), size=n, p=[(1 - p0) / 2, p0, (1 - p0) / 2]
    )


def test_roundtrip_and_mutant():
    for n, p0 in ((256 * 7 + 13, 0.37), (1024, 0.5), (300, 0.9), (256, 0.0)):
        q = random_trits(n, p0, n)
        assert ts.verify(q), (n, p0)
        assert ts.verify(q, B=1024), (n, p0)
        if (q != ts.ZERO).sum() > 2:
            assert not ts.verify(q, flip_sign_bit=1), (
                n,
                p0,
            )  # a flipped sign bit must be seen


def test_decode_block_uses_offset_only():
    q = random_trits(256 * 3, 0.4, 1)
    mb, sb, off = ts.encode_split(q, 256)
    assert off.tolist() == [0, int((q[:256] != 1).sum()), int((q[:512] != 1).sum())]
    assert np.array_equal(
        ts.decode_block(mb, sb, int(off[2]), 512, 256, q.size), q[512:]
    )
    # a wrong offset decodes to something else (unless the shift happens to match)
    assert not np.array_equal(
        ts.decode_block(mb, sb, int(off[2]) + 1, 512, 256, q.size), q[512:]
    )


def test_sizes_by_hand():
    q = np.array([1, 1, 0, 2, 1, 2] * 100, np.uint8)  # 600 weights, 300 zeros
    r = ts.measure(q, verify_it=True, mutant=True)
    assert r["zeros"] == 300 and r["plus"] == 200
    assert r["raw_bits"] == 600 + 300
    nb = math.ceil(600 / 256)
    assert r["split256_bits"] == 900 + nb * (256 * 32).bit_length() + 32
    assert r["p1_definition_bits"] == 900 + 16 * nb
    assert abs(r["mask_entropy_bits"] - 600) < 1e-9  # p0 = 0.5: one bit per mask bit
    assert r["verified_lossless"] and r["mutant_sign_bit_flipped_detected"]


def hb(p):
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def test_entropies_by_hand():
    # 600 weights: 300 zeros, 200 plus, 100 minus; mask bits 0,0,1,1,0,1 repeat every 6
    q = np.array([1, 1, 0, 2, 1, 2] * 100, np.uint8)
    r = ts.measure(q, verify_it=False, mutant=False)
    assert abs(r["trit_entropy_bits"] - 600 * (1 + 0.5 * hb(2 / 3))) < 1e-9
    # mask: 75 bytes, period 24 bits = 3 distinct bytes, 25 each
    assert r["mask_bytes"] == 75
    assert abs(r["mask_bytes_entropy_bits"] - 75 * math.log2(3)) < 1e-9
    assert (
        r["mask_bytes_huffman_bits"] == 25 * (1 + 2 + 2) + 5 * 256
    )  # lengths 1, 2, 2 + table
    # signs: 0,1,1 repeat (minus, plus, plus): 300 bits, 38 bytes (last padded), period 3 bytes
    assert r["sign_bytes"] == 38


def test_bytes_code_by_hand():
    bits = np.array(
        [1, 0, 0, 0, 0, 0, 0, 0] * 3 + [0] * 8, np.uint8
    )  # bytes 0x80 x3, 0x00 x1
    e, h, _c, lengths, packed = ts.bytes_code(bits)
    assert packed.tolist() == [0x80, 0x80, 0x80, 0x00]
    assert abs(e - 4 * hb(0.75)) < 1e-9
    assert h == 4 * 1 + 5 * 256 and lengths[0x80] == 1 and lengths[0] == 1


def row(name):
    """A synthetic tensor row: 1000 weights; the mask codes well (640 < 1000 bits raw), the signs
    do not (720 > 600 raw), split offsets 70 bits."""
    r = {
        "name": name,
        "weights": 1000,
        "zeros": 400,
        "stored_bits": 2000 + 16 * 3,
        "trit_entropy_bits": 1500.0,
        "raw_bits": 1600,
        "p1_definition_bits": 1648,
        "split256_bits": 1700,
        "split1024_bits": 1670,
    }
    for k, nbytes, huff, i8, fx in (
        ("mask", 125, 600, 50, 40),
        ("sign", 75, 700, 30, 20),
    ):
        r[f"{k}_bytes"], r[f"{k}_bytes_huffman_bits"] = nbytes, huff
        r[f"{k}_bytes_entropy_bits"] = huff - 10.0
        for nbb in ts.MASK_BLOCKS:
            r[f"{k}_index{nbb}_idx8_bits"], r[f"{k}_index{nbb}_fixed_bits"] = i8, fx
            r[f"{k}_index{nbb}_idx8_escapes"] = 0
    return r


def test_summary_coded_both_by_hand():
    s = ts.summarize([row("a"), row("b")])
    for nbb in ts.MASK_BLOCKS:
        # mask coded 600 + 40, signs raw 600 (coded would be 720), split offsets 1670 - 1600
        assert (
            abs(s[f"coded_both_index{nbb}_bits_per_weight"] - (640 + 600 + 70) / 1000)
            < 1e-12
        )
        assert abs(s[f"mask_huffman_index{nbb}_bits_per_bit"] - 640 / 1000) < 1e-12
    assert abs(s["trit_entropy_bits_per_weight"] - 1.5) < 1e-12
    assert abs(s["split1024_bits_per_weight"] - 1.67) < 1e-12
