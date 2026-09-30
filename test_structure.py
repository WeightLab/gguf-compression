"""Tests for structure.py on inputs with a known answer; each must fail on a broken
version (mutants listed in results/structure/mutants.txt). Run: python test_structure.py"""

import numpy as np

import structure as st

RNG = np.random.default_rng(0)


def bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def smooth(n=300, m=200):
    y, x = np.mgrid[0:n, 0:m] / 50.0
    return (np.sin(x) * np.cos(y) + np.exp(-((x - 2) ** 2 + (y - 3) ** 2))).astype(np.float32)


def test_to_f32():
    assert st.to_f32(np.array([0x3F80, 0xC000], np.uint16)).tolist() == [1.0, -2.0]


def test_corr_noise_and_smooth():
    noise = RNG.standard_normal((300, 200)).astype(np.float32)
    assert abs(st.neighbour_corr(noise, 0)) < 0.02 and abs(st.neighbour_corr(noise, 1)) < 0.02
    s = smooth()
    assert st.neighbour_corr(s, 0) > 0.99 and st.neighbour_corr(s, 1) > 0.99
    ref = np.corrcoef(s[:, :-1].ravel(), s[:, 1:].ravel())[0, 1]
    assert abs(st.neighbour_corr(s, 1) - ref) < 1e-9


def test_corr_slices(monkeypatch=None):
    s = RNG.standard_normal((50, 40)).cumsum(0).astype(np.float32)  # correlated vertically
    whole = st.neighbour_corr(s, 0)
    old, st.CHUNK = st.CHUNK, 7
    try:
        assert abs(st.neighbour_corr(s, 0) - whole) < 1e-9
        assert abs(st.neighbour_corr(s, 1) - np.corrcoef(s[:, :-1].ravel(), s[:, 1:].ravel())[0, 1]) < 1e-9
    finally:
        st.CHUNK = old


def test_lowfreq():
    noise = RNG.standard_normal((512, 256)).astype(np.float32)
    assert abs(st.lowfreq_share(noise) - 0.25) < 0.02
    assert st.lowfreq_share(smooth()) > 0.9


def test_sv_shares():
    u, v = RNG.standard_normal((200, 1)), RNG.standard_normal((1, 50))
    assert st.sv_shares((u @ v).astype(np.float32))[0] > 0.999  # rank 1
    q, _ = np.linalg.qr(RNG.standard_normal((200, 50)))
    s10, s25 = st.sv_shares(q.astype(np.float32))  # all singular values 1
    assert abs(s10 - 5 / 50) < 1e-6 and abs(s25 - 12 / 50) < 1e-6


def test_exp_entropies():
    rows = np.repeat(2.0 ** RNG.integers(-16, 0, (20000, 1)), 8, axis=1)  # one exponent per row
    h, h_left, h_up = st.exp_entropies(bf16(rows))
    assert abs(h - 4) < 0.01  # 16 equally likely exponents
    assert abs(h_left) < 1e-9  # the left neighbour always has the same exponent
    assert abs(h_up - h) < 0.02  # rows are independent
    iid = bf16(RNG.standard_normal((400, 300)))
    h, h_left, h_up = st.exp_entropies(iid)
    assert 0 <= h - h_left < 0.02 and 0 <= h - h_up < 0.02
    old, st.CHUNK = st.CHUNK, 13
    try:
        assert np.allclose(st.exp_entropies(iid), (h, h_left, h_up), atol=1e-12)
    finally:
        st.CHUNK = old


def test_greedy_chain():
    t = np.linspace(0, 3, 200)
    sig = np.stack([np.cos(t), np.sin(t), np.cos(2 * t)], axis=1) + 2.0  # a smooth curve
    shuffled = sig[RNG.permutation(200)]
    order, before, after = st.greedy_chain(shuffled)
    assert sorted(order.tolist()) == list(range(200))
    assert after > before and after > 0.999


if __name__ == "__main__":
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
