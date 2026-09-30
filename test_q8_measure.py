"""Tests for q8_measure: each one must fail on a broken version (checked by the mutants
listed in the README, run with MUTANT=...)."""

import numpy as np

import q8_measure as m


def sample(n=64 * 500, seed=0):
    rng = np.random.default_rng(seed)
    q = np.clip(np.round(rng.laplace(0, 20, n)), -127, 127).astype(np.int8)
    return q.view(np.uint8) ^ np.uint8(0x80)


def test_kraft_and_bounds():
    sym = sample()
    c = np.bincount(sym, minlength=256)
    L = m.huffman_lengths(c)
    assert (L[c > 0] > 0).all() and (L[c == 0] == 0).all()
    assert abs(sum(2.0 ** -int(l) for l in L if l) - 1.0) < 1e-12  # a complete prefix code
    avg = (c * L).sum() / c.sum()
    h = m.entropy(c)
    assert h <= avg < h + 1


def test_length_limit():
    c = np.array([2**i for i in range(40)], dtype=np.int64)  # Fibonacci-like: deep tree
    L = m.huffman_lengths(c, maxlen=12)
    assert L.max() <= 12
    assert sum(2.0 ** -int(l) for l in L if l) <= 1.0


def test_roundtrip_and_corruption():
    sym = sample()
    L = m.huffman_lengths(np.bincount(sym, minlength=256))
    assert m.verify(sym, L)
    assert not m.verify(sym, L, flip_bit=1000)


def test_canonical_codes_uint8_lengths():
    # main() keeps lengths as uint8; codes above 255 must not wrap (a bug found 2026-09-30).
    sym = sample()
    L8 = m.huffman_lengths(np.bincount(sym, minlength=256)).astype(np.uint8)
    assert np.array_equal(m.canonical_codes(L8), m.canonical_codes(L8.astype(np.int64)))
    assert m.canonical_codes(L8).max() > 255


def test_index_escape():
    bits = np.array([100, 100 + 254, 100 + 255, 100], dtype=np.int64)
    idx, esc, mn = m.index_cost(bits)
    assert (esc, mn) == (1, 100)
    assert idx == 4 * 8 + 32 + 64


if __name__ == "__main__":  # runs without pytest; exit 1 on any failure
    import sys
    import traceback

    bad = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", k)
            except Exception:  # noqa: BLE001 -- any error in a test is a failure
                bad += 1
                print("FAIL", k)
                traceback.print_exc()
    sys.exit(1 if bad else 0)
