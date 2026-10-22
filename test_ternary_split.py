"""Tests of ternary_split: the roundtrip on random trits, its failure on a corrupted stream,
and the sizes against hand counts. Run: python -m pytest test_ternary_split.py -q"""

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
