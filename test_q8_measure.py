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


def test_index_fixed_width():
    import kq_measure

    bits = np.array([100, 100 + 254, 100 + 255, 100 + 256, 100], dtype=np.int64)
    idx, w = kq_measure.index_bits_fixed(bits)
    assert w == 9  # 256 needs 9 bits
    assert idx == 5 * 9 + 32 + 5
    assert kq_measure.index_bits_fixed(np.array([7, 7]))[1] == 1


def test_kq_measure_slices_equal_whole():
    # Sliced block sums (large tensors) must equal one pass over the whole tensor.
    import kq_measure

    rng = np.random.default_rng(3)
    nb = 64
    q = np.clip(np.round(rng.normal(32, 1, (nb, 256)) * rng.choice([1.0, 15.0], (nb, 1)) + 0.5), 0, 63)
    f = {"q": q.astype(np.uint8), "scales": np.zeros((nb, 16), np.int8), "d": np.ones(nb, np.float16)}
    whole = kq_measure.measure("Q6_K", f, verify_it=False)
    old = kq_measure.SLICE_BLOCKS
    kq_measure.SLICE_BLOCKS = 1  # 2048 symbols per slice: 8 slices here
    try:
        sliced = kq_measure.measure("Q6_K", f, verify_it=False)
    finally:
        kq_measure.SLICE_BLOCKS = old
    assert sliced == whole


def test_kq_summary_total_is_sum_of_parts():
    # The coded total = q Huffman + index + metadata fields, nothing else (a bug found
    # 2026-09-30 counted the per-tensor index{B}_best_bits as metadata).
    import kq_measure

    rng = np.random.default_rng(4)
    rows = []
    for kind, nb in (("Q6_K", 40), ("Q4_K", 24)):
        f = {
            "q": rng.integers(0, kq_measure.ALPHABET[kind], (nb, 256), dtype=np.uint8),
            "d": rng.random(nb).astype(np.float16),
        }
        if kind == "Q6_K":
            f["scales"] = rng.integers(-128, 128, (nb, 16)).astype(np.int8)
        else:
            f.update(
                scales=rng.integers(0, 64, (nb, 8), dtype=np.uint8),
                mins=rng.integers(0, 64, (nb, 8), dtype=np.uint8),
                dmin=rng.random(nb).astype(np.float16),
            )
        rows.append({"name": kind, "type": kind, **kq_measure.measure(kind, f, verify_it=False)})
    s = kq_measure.summarize(rows)["all"]
    meta = sum(r[f"{k}_best_bits"] for r in rows for k in kq_measure.STORED_BITS[r["type"]] if k != "q")
    for b in kq_measure.BLOCKS:
        idx = sum(min(r[f"index{b}_bits"], r[f"index{b}_fixed_bits"]) for r in rows)
        expect = sum(r["q_huffman_bits"] for r in rows) + idx + meta
        assert s[f"total_best{b}_bytes"] == -(-expect // 8)


def test_trit_groups_and_tq2():
    import kq_measure

    t = np.array([0, 1, 2, 2, 1, 2, 0], np.uint8)
    g, pad = kq_measure.trit_groups(t)
    assert pad == 3 and g.tolist() == [0 + 3 + 18 + 54 + 81, 2 + 0 + 9 + 27 + 81]
    rng = np.random.default_rng(5)
    nb = 40
    f = {"q": rng.choice(3, (nb, 256), p=[0.3, 0.4, 0.3]).astype(np.uint8), "d": np.ones(nb, np.float16)}
    r = kq_measure.measure("TQ2_0", f, verify_it=True)
    assert r["stored_bits"] == nb * 66 * 8 and r["verified_lossless"]
    assert sum(r["trit_counts"]) == nb * 256
    h = r["trit_entropy_bits"] / (nb * 256)
    assert abs(h - 1.571) < 0.01  # entropy of (0.3, 0.4, 0.3)
    assert r["q_entropy_bits"] <= r["trit_entropy_bits"] + 1e-6  # groups of iid trits: no more than 5 x trit entropy
    g = {"q": rng.choice(3, (41, 256)).astype(np.uint8), "d": np.ones(41, np.float16)}  # 2100 groups
    r2 = kq_measure.measure("TQ2_0", g, verify_it=False)
    assert r2["group_padding"] == 4 and r2["index64_escapes"] == 0
    # 2100 groups: 32 full blocks of 64 and a short one, which gets a 32-bit offset of its own
    assert r2["index64_bits"] == 32 * 8 + 32 + 32
    assert r2["index2048_bits"] == 1 * 8 + 32 + 32 and r2["index2048_escapes"] == 0
    f["q"][0, 0] = 3
    try:
        kq_measure.measure("TQ2_0", f, verify_it=False)
        raise AssertionError("code 3 accepted")
    except ValueError:
        pass


def test_field_code_constant():
    import kq_measure

    assert kq_measure.field_code(np.full(1000, 0.25, np.float16)) == (0.0, 16)
    h, bits = kq_measure.field_code(np.array([0.25, 0.5] * 500, np.float16))
    assert abs(h - 1000) < 1e-9 and bits == 1000 + 2 * 21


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
