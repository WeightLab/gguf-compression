"""Tests of gguf_pack: fields and Q8_0 tensors roundtrip through the written bytes, both index forms
(with escapes and a short last block), and corruptions that must change the output.
Run: python -m pytest test_gguf_pack.py -q"""

import io
import struct

import numpy as np
import pytest

import gguf_pack as gp
from q8_measure import huffman_lengths


def skewed(n, seed, k=256):
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, k + 1) ** 1.2
    return rng.choice(k, size=n, p=p / p.sum()).astype(np.int64)


def roundtrip(sym, B):
    lengths = huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    f, acct = io.BytesIO(), {}
    gp.encode_field(f, sym, lengths, B, acct, "x")
    f.seek(0)
    return gp.decode_field(f, len(sym), lengths, B), acct, f.getvalue(), lengths


@pytest.mark.parametrize("n,B", [(64 * 40, 64), (64 * 33 + 17, 64), (256 * 70 + 1, 256), (5, 64)])
def test_field_roundtrip(n, B):
    sym = skewed(n, n)
    out, acct, _, lengths = roundtrip(sym, B)
    assert np.array_equal(out, sym)
    assert acct["x_stream_bits"] == int(lengths[sym].sum())


def test_index_forms_and_escapes():
    rng = np.random.default_rng(0)
    for bb, form in ((rng.integers(400, 450, 1000), 1), (np.r_[rng.integers(400, 600, 998), [900, 1000]], 0)):
        bb = bb.astype(np.int64)
        f = io.BytesIO()
        assert gp.write_index(f, bb) == form
        f.seek(0)
        starts = gp.read_index(f, len(bb))
        assert np.array_equal(starts, np.cumsum(bb) - bb)
    assert gp.index_choice(np.r_[rng.integers(400, 600, 998), [900, 1000]].astype(np.int64))[0] == 0


def q8_tensor(nblocks, seed, distinct_d=50):
    rng = np.random.default_rng(seed)
    q = (skewed(nblocks * 32, seed) - 128).astype(np.int8).reshape(nblocks, 32)
    dvals = rng.standard_normal(distinct_d).astype(np.float16)
    d = dvals[rng.integers(0, distinct_d, nblocks)]
    return d, q


def raw_q8(d, q):
    out = np.empty((len(d), 34), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


@pytest.mark.parametrize("distinct_d", [50, 5000])  # coded d, and raw d (too many values to pay)
def test_q8_roundtrip(distinct_d):
    d, q = q8_tensor(3 * 64 + 5, 7, distinct_d)
    for B in (64, 256):
        f, acct = io.BytesIO(), {}
        gp.encode_q8(f, d, q, B, acct)
        assert acct["d_mode"] == (1 if distinct_d == 50 else 0)
        f.seek(0)
        assert gp.decode_q8(f, B) == raw_q8(d, q)


def encoded(B=64):
    d, q = q8_tensor(400, 3)
    f, acct = io.BytesIO(), {}
    gp.encode_q8(f, d, q, B, acct)
    return bytearray(f.getvalue()), raw_q8(d, q), acct


def decodes_to(buf, want, B=64):
    try:
        return gp.decode_q8(io.BytesIO(bytes(buf)), B) == want
    except (ValueError, IndexError):
        return False


def test_unmodified_decodes():
    buf, want, _ = encoded()
    assert decodes_to(buf, want)


def test_flipped_stream_bit_detected():
    buf, want, acct = encoded()
    # q stream ends where the d field starts; flip a bit in its middle
    q_end = 8 + 160 + acct["q_index_bytes"] + acct["q_stream_bytes"]
    buf[q_end - acct["q_stream_bytes"] // 2] ^= 0x10
    assert not decodes_to(buf, want)


def test_wrong_index_field_detected():
    buf, want, acct = encoded()
    p = 8 + 160 + 5  # first per-block field (after form and shortest length)
    if acct["q_index_form"] == 0:
        buf[p + 3] = (buf[p + 3] + 1) % 255
    else:
        buf[p + 1] ^= 0x40  # after the width byte
    assert not decodes_to(buf, want)


def test_wrong_superblock_offset_detected():
    buf, want, acct = encoded()
    so_end = 8 + 160 + acct["q_index_bytes"]
    (v,) = struct.unpack_from("<I", buf, so_end - 4)  # the last superblock offset
    struct.pack_into("<I", buf, so_end - 4, v + 3)
    assert not decodes_to(buf, want)


def tiny_gguf(path, rng):
    """A GGUF v3 file: one F32 tensor, one Q8_0 tensor of 9 blocks (not a multiple of 64 symbols
    per index block), the 32-byte alignment padding between them."""

    def name(x):
        return struct.pack("<Q", len(x)) + x.encode()

    d, q = q8_tensor(9, 5)
    f32 = rng.standard_normal(7).astype("<f4").tobytes()
    q8 = raw_q8(d, q)
    q8_off = (len(f32) + 31) // 32 * 32
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
    hdr += name("a.norm") + struct.pack("<IQIQ", 1, 7, 0, 0)
    hdr += name("a.weight") + struct.pack("<IQIQ", 1, 9 * 32, 8, q8_off)
    hdr += b"\0" * (-len(hdr) % 32)
    data = f32 + b"\x00" * (q8_off - len(f32)) + q8
    path.write_bytes(hdr + data)


@pytest.mark.parametrize("B", [64, 256, 1000])
def test_file_roundtrip(tmp_path, B):
    src, out, back = tmp_path / "t.gguf", tmp_path / "t.gqz", tmp_path / "back.gguf"
    tiny_gguf(src, np.random.default_rng(1))
    gp.pack(str(src), str(out), B, None)
    gp.unpack(str(out), str(back))
    assert back.read_bytes() == src.read_bytes()
