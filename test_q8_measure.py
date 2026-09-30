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


def test_kq_measure_uniform_q4k():
    # Uniform 4-bit q: Huffman is exactly 4 bits per symbol (+ table); stored bits add up.
    import kq_measure

    rng = np.random.default_rng(1)
    nb = 64
    f = {
        "q": rng.integers(0, 16, (nb, 256), dtype=np.uint8),
        "scales": rng.integers(0, 64, (nb, 8), dtype=np.uint8),
        "mins": rng.integers(0, 64, (nb, 8), dtype=np.uint8),
        "d": rng.random(nb).astype(np.float16),
        "dmin": rng.random(nb).astype(np.float16),
    }
    r = kq_measure.measure("Q4_K", f, verify_it=True)
    assert r["stored_bits"] == nb * 144 * 8
    assert r["q_huffman_bits"] == 4 * nb * 256 + 5 * 16
    assert r["index256_escapes"] == 0 and r["index256_bits"] == nb * 8 + 2 * 32
    assert r["verified_lossless"]


def test_kq_measure_index_skewed_q6k():
    # Skewed 6-bit q: block lengths vary; the index must match a plain per-block sum.
    import kq_measure

    rng = np.random.default_rng(2)
    nb = 200
    spread = rng.choice([1.0, 15.0], size=(nb, 1))  # narrow and wide blocks: lengths far apart
    q = np.clip(np.round(rng.normal(32, 1, (nb, 256)) * spread - 31 * spread), 0, 63).astype(np.uint8)
    f = {"q": q, "scales": rng.integers(-128, 128, (nb, 16)).astype(np.int8), "d": rng.random(nb).astype(np.float16)}
    r = kq_measure.measure("Q6_K", f, verify_it=False)
    L = m.huffman_lengths(np.bincount(q.reshape(-1), minlength=64))
    for b in (64, 256):
        bb = [int(sum(int(L[s]) for s in blk)) for blk in q.reshape(-1, b)]
        assert r[f"index{b}_block_bits_range"] == max(bb) - min(bb) > 0
        esc = sum(x - min(bb) >= 255 for x in bb)
        assert r[f"index{b}_escapes"] == esc
        if b == 256:
            assert esc > 0  # the escape path is exercised
        assert r[f"index{b}_bits"] == len(bb) * 8 + -(-len(bb) // 32) * 32 + 64 * esc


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
