"""f16_split against entropies computed directly from the values (ground truth), and the chunked read against a whole read."""

import numpy as np
import pytest

import f16_split as f


def direct(x):
    _, c = np.unique(x, return_counts=True)
    p = c / x.size
    return float(-(p * np.log2(p)).sum())


VALUES = np.random.default_rng(7).integers(0, 65536, 200_000).astype(np.int64) & np.random.default_rng(8).integers(
    0, 65536, 200_000
)


@pytest.mark.parametrize(
    "typ,first,second,exponent",
    [
        (
            "F16",
            lambda v: ((v >> 10) & 31) * 8 + (v & 7),
            lambda v: (v >> 15) * 128 + ((v >> 3) & 127),
            lambda v: (v >> 10) & 31,
        ),
        ("BF16", lambda v: (v >> 7) & 255, lambda v: (v >> 15) * 128 + (v & 127), lambda v: (v >> 7) & 255),
    ],
)
def test_bits_equal_direct_entropies(typ, first, second, exponent):
    h = np.bincount(VALUES, minlength=65536)
    whole, a, b, e, raw = f.bits(h, typ)
    assert whole == pytest.approx(direct(VALUES))
    assert a == pytest.approx(direct(first(VALUES)))
    assert b == pytest.approx(direct(second(VALUES)))
    assert e == pytest.approx(direct(exponent(VALUES)))
    assert raw == (11 if typ == "F16" else 8)


def test_chunked_histogram_equals_whole(tmp_path):
    path = tmp_path / "t.bin"
    pad = b"\xff" * 6
    path.write_bytes(pad + VALUES.astype("<u2").tobytes() + pad)
    t = {"nbytes": VALUES.size * 2, "abs_offset": len(pad)}
    assert np.array_equal(f.histogram(str(path), t, chunk=1009), np.bincount(VALUES, minlength=65536))
