"""Tests of gguf_pack: streams and every tensor type roundtrip through the written bytes, both index forms
(with escapes and a short last block), the three field modes (coded, raw, constant), a whole synthetic
GGUF file at several B, and corruptions that must change the output.
Run: python -m pytest test_gguf_pack.py -q"""

import io
import struct

import numpy as np
import pytest

import gguf_pack as gp
import kquants
from q8_measure import huffman_lengths

RANGES = {
    "Q8_0": 256,
    "Q6_K": 64,
    "Q5_K": 32,
    "Q4_K": 16,
    "IQ4_XS": 16,
    "TQ2_0": 3,
    "F16": 256,
    "BF16": 256,
}


def skewed(n, seed, k=256):
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, k + 1) ** 1.2
    return rng.choice(k, size=n, p=p / p.sum())


def stream_roundtrip(sym, B):
    lengths = huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    f, acct = io.BytesIO(), {}
    gp.encode_stream(f, sym.astype(np.uint8), lengths, B, acct, "x")
    f.seek(0)
    return gp.decode_stream(f, len(sym), lengths, B), acct, lengths


@pytest.mark.parametrize(
    "n,B", [(64 * 40, 64), (64 * 33 + 17, 64), (256 * 70 + 1, 256), (5, 64)]
)
def test_stream_roundtrip(n, B):
    sym = skewed(n, n)
    out, acct, lengths = stream_roundtrip(sym, B)
    assert np.array_equal(out, sym)
    assert acct["x_stream_bits"] == int(lengths[sym].sum())


def test_index_forms_and_escapes():
    rng = np.random.default_rng(0)
    for bb, form in (
        (rng.integers(400, 450, 1000), 1),
        (np.r_[rng.integers(400, 600, 998), [900, 1000]], 0),
    ):
        bb = bb.astype(np.int64)
        f = io.BytesIO()
        assert gp.write_index(f, bb) == form
        f.seek(0)
        assert np.array_equal(gp.read_index(f, len(bb)), np.cumsum(bb) - bb)


def test_wide_index_past_u32():
    # block lengths of about 2^30 bits: superblock offsets past 2^32 need the wide (u64) form
    bb = (np.full(70, 1 << 30) + np.arange(70)).astype(np.int64)
    with pytest.raises(ValueError):
        gp.write_index(io.BytesIO(), bb)
    f = io.BytesIO()
    gp.write_index(f, bb, True)
    assert f.getvalue()[0] & gp.WIDE_FLAG
    f.seek(0)
    assert np.array_equal(gp.read_index(f, len(bb)), np.cumsum(bb) - bb)


@pytest.mark.parametrize("n,B", [(64 * 40, 64), (64 * 33 + 17, 64)])
def test_wide_stream_roundtrip(monkeypatch, n, B):
    sym = skewed(n, 3)
    lengths = huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    last = int(
        gp.block_bits(sym.astype(np.uint8), lengths, B)[:-1].sum()
    )  # start bit of the last block
    for limit, wide in (
        (last, True),
        (last + 1, False),
    ):  # the boundary: wide from WIDE on
        monkeypatch.setattr(gp, "WIDE", limit)
        f, acct = io.BytesIO(), {}
        gp.encode_stream(f, sym.astype(np.uint8), lengths, B, acct, "x")
        assert acct["x_index_wide"] == wide
        assert bool(f.getvalue()[0] & gp.WIDE_FLAG) == wide
        assert acct["x_index_model_bits"] == gp.stream_index_bits(
            gp.block_bits(sym.astype(np.uint8), lengths, B), n, B
        )
        f.seek(0)
        monkeypatch.setattr(
            gp, "WIDE", 1 << 32
        )  # the decoder reads the flag, not the limit
        assert np.array_equal(gp.decode_stream(f, n, lengths, B), sym), (limit, wide)


def fields_of(kind, nblk, seed, meta="few"):
    """Fields of nblk blocks: q skewed over the type's range; metadata from few values (coded), many
    values (raw) or one value (constant)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, (per, dtype) in gp.SPEC[kind].items():
        m = nblk * per
        if name == "q":
            v = skewed(m, seed, RANGES[kind]).astype(np.uint8)
        elif dtype == "<f2":
            k = {"few": 40, "many": 60000, "one": 1}[meta]
            pool = (
                rng.standard_normal(k).astype(np.float16)
                if k > 1
                else np.array([0.5], np.float16)
            )
            v = (
                pool[rng.integers(0, k, m)]
                if meta != "many"
                else rng.integers(0, 1 << 16, m).astype(np.uint16).view(np.float16)
            )
        else:
            hi = 256 if dtype == "i1" or name == "m" else 64
            if meta == "one":
                v = np.full(m, 7, np.uint8)
            elif meta == "few":
                v = skewed(m, seed + 1, hi).astype(np.uint8)
            else:
                v = rng.integers(0, hi, m).astype(np.uint8)
            v = v.view(np.int8) if dtype == "i1" else v
        out[name] = v.reshape(nblk, per) if per > 1 else v
    return out


def tensor_bytes(kind, fields):
    return np.asarray(kquants.PACK[kind](fields)).tobytes()


@pytest.mark.parametrize("kind", gp.TYPES)
@pytest.mark.parametrize("meta", ["few", "many", "one"])
def test_tensor_roundtrip(kind, meta):
    nblk = (
        8 * 64 * 8 + 5 if gp.PER_BLOCK[kind] <= 32 else 64 * 8 + 3
    )  # enough values for coding to pay
    fields = fields_of(kind, nblk, 7, meta)
    want = tensor_bytes(kind, fields)
    unpacked = kquants.UNPACK[kind](
        np.frombuffer(want, np.uint8)
    )  # as pack() gets them from the file
    for B in (64, 256):
        f, acct = io.BytesIO(), {}
        gp.encode_tensor(f, kind, unpacked, B, acct)
        f.seek(0)
        assert gp.decode_tensor(f, B) == want
        meta_modes = {acct[f"{k}_mode"] for k in gp.SPEC[kind] if k != "q"}
        # few values: something is coded; many: something stays raw; one: every field stored once
        assert {
            "few": 1 in meta_modes,
            "many": 0 in meta_modes,
            "one": meta_modes == {2},
        }[meta], meta_modes


def encoded(kind="Q6_K", B=64):
    fields = fields_of(kind, 300, 3)
    want = tensor_bytes(kind, fields)
    f, acct = io.BytesIO(), {}
    gp.encode_tensor(
        f, kind, kquants.UNPACK[kind](np.frombuffer(want, np.uint8)), B, acct
    )
    return bytearray(f.getvalue()), want, acct


def decodes_to(buf, want, B=64):
    try:
        return gp.decode_tensor(io.BytesIO(bytes(buf)), B) == want
    except (ValueError, IndexError):
        return False


Q_START = 9 + 1 + 40  # type + weights, q mode byte, Q6_K q table (64 lengths x 5 bits)


def test_unmodified_decodes():
    buf, want, _ = encoded()
    assert decodes_to(buf, want)


def test_flipped_stream_bit_detected():
    buf, want, acct = encoded()
    q_end = Q_START + acct["q_index_bytes"] + acct["q_stream_bytes"]
    buf[q_end - acct["q_stream_bytes"] // 2] ^= 0x10
    assert not decodes_to(buf, want)


def test_wrong_index_field_detected():
    buf, want, acct = encoded()
    p = Q_START + 5  # first per-block field (after form and shortest length)
    if acct["q_index_form"] == 0:
        buf[p + 3] = (buf[p + 3] + 1) % 255
    else:
        buf[p + 1] ^= 0x40  # after the width byte
    assert not decodes_to(buf, want)


def test_wrong_superblock_offset_detected():
    buf, want, acct = encoded()
    so_end = Q_START + acct["q_index_bytes"]
    (v,) = struct.unpack_from("<I", buf, so_end - 4)  # the last superblock offset
    struct.pack_into("<I", buf, so_end - 4, v + 3)
    assert not decodes_to(buf, want)


def test_metadata_stream_bit_detected():
    buf, want, acct = encoded()
    assert acct["scales_mode"] == 1
    end = (
        Q_START + acct["q_index_bytes"] + acct["q_stream_bytes"] + acct["scales_bytes"]
    )
    buf[end - 3] ^= 0x01
    assert not decodes_to(buf, want)


def tiny_gguf(path, rng):
    """A GGUF v3 file: an F32 tensor, then one tensor of each type, 32-byte aligned with padding."""

    def name(x):
        return struct.pack("<Q", len(x)) + x.encode()

    parts = [rng.standard_normal(7).astype("<f4").tobytes()]
    infos = [("a.norm", 7, 0)]
    for i, kind in enumerate(gp.TYPES):
        nblk = {32: 9, 256: 3, 1: 5000}[
            gp.PER_BLOCK[kind]
        ]  # 16-bit types: enough values for coding to pay
        parts.append(tensor_bytes(kind, fields_of(kind, nblk, 11 + i)))
        infos.append((f"t{i}.weight", nblk * gp.PER_BLOCK[kind], kquants_type_id(kind)))
    data, offs = b"", []
    for p in parts:
        data += b"\x00" * (-len(data) % 32)
        offs.append(len(data))
        data += p
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(parts), 0)
    for (nm, n, t), o in zip(infos, offs, strict=True):
        hdr += name(nm) + struct.pack("<IQIQ", 1, n, t, o)
    hdr += b"\x00" * (-len(hdr) % 32)
    path.write_bytes(hdr + data)


def kquants_type_id(kind):
    import gguf_read

    return next(k for k, v in gguf_read.GGML.items() if v[0] == kind)


@pytest.mark.parametrize("B", [64, 256, 1000])
def test_file_roundtrip(tmp_path, B):
    src, out, back = tmp_path / "t.gguf", tmp_path / "t.gqz", tmp_path / "back.gguf"
    tiny_gguf(src, np.random.default_rng(1))
    gp.pack(str(src), str(out), B, None)
    gp.unpack(str(out), str(back))
    assert back.read_bytes() == src.read_bytes()


def test_short_last_block_left_out_of_the_index():
    # 100 full blocks and one of 1 symbol: with the short block in the fields the shortest length would
    # drop to a few bits and widen every field (the bug of the first TQ2_0 run, 2026-10-29)
    sym = skewed(64 * 100 + 1, 5)
    lengths = huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    bb = gp.block_bits(sym.astype(np.uint8), lengths, 64)
    f, acct = io.BytesIO(), {}
    gp.encode_stream(f, sym.astype(np.uint8), lengths, 64, acct, "x")
    expected_bits = (
        gp.index_choice(bb[:-1])[1] + 32
    )  # computed here, not through stream_index_bits
    assert (
        acct["x_index_bytes"] * 8 <= expected_bits + 8 * 16
    )  # plus form, shortest length, padding
    assert (
        acct["x_index_bytes"] * 8 < gp.index_choice(bb)[1]
    )  # smaller than with the short block in


@pytest.mark.parametrize("kind", gp.SIXTEEN)
def test_sixteen_bit_fields_against_the_bit_layout(kind):
    # every 16-bit pattern; fields against the formats' definitions, written here with no shared code
    v = np.arange(65536, dtype="<u2")
    f = kquants.UNPACK[kind](v.view(np.uint8))
    sign = v >> 15
    if kind == "F16":
        assert np.array_equal(f["q"], ((v >> 10) & 31) * 8 + (v & 7))
        assert np.array_equal(f["m"], sign * 128 + ((v & 0x3FF) >> 3))
    else:
        assert np.array_equal(f["q"], (v >> 7) & 255)
        assert np.array_equal(f["m"], sign * 128 + (v & 127))
    assert np.array_equal(np.asarray(kquants.PACK[kind](f)), v)


@pytest.mark.parametrize("kind", gp.SIXTEEN)
def test_sixteen_bit_tensor_with_one_value(kind):
    # q with one symbol (one code of length 1) and m constant
    want = np.full(5000, 0x3F80, "<u2").tobytes()
    f = io.BytesIO()
    gp.encode_tensor(
        f, kind, kquants.UNPACK[kind](np.frombuffer(want, np.uint8)), 256, {}
    )
    assert f.tell() < 2000
    f.seek(0)
    assert gp.decode_tensor(f, 256) == want


@pytest.mark.parametrize("kind", gp.SIXTEEN)
def test_small_sixteen_bit_tensor_stays_raw(tmp_path, kind):
    # 8 values cannot pay for a code table: the chunk is raw and the file still restores
    import gguf_read

    src, out, back = tmp_path / "t.gguf", tmp_path / "t.gqz", tmp_path / "b.gguf"
    data = np.arange(8, dtype="<u2").tobytes()
    t = next(k for k, v in gguf_read.GGML.items() if v[0] == kind)
    name = b"a.norm"
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", len(name)) + name
    hdr += struct.pack("<IQIQ", 1, 8, t, 0)
    hdr += b"\x00" * (-len(hdr) % 32)
    src.write_bytes(hdr + data)
    gp.pack(str(src), str(out), 64, None)
    gp.unpack(str(out), str(back))
    assert back.read_bytes() == src.read_bytes()
    assert out.read_bytes().endswith(struct.pack("<BQ", 0, len(data)) + data)


def test_other_types_read_and_stored_raw(tmp_path):
    # a Q5_0 tensor (type 6, 22 bytes per 32 weights) between two F32 ones: its size read right, the file restored
    import gguf_read

    rng = np.random.default_rng(3)
    src, out, back = tmp_path / "t.gguf", tmp_path / "t.gqz", tmp_path / "b.gguf"
    parts = [
        rng.standard_normal(8).astype("<f4").tobytes(),
        rng.integers(0, 256, 3 * 22, dtype=np.uint8).tobytes(),
        rng.standard_normal(8).astype("<f4").tobytes(),
    ]
    infos = [(b"a", 8, 0), (b"b", 96, 6), (b"c", 8, 0)]
    data, offs = b"", []
    for p in parts:
        data += b"\x00" * (-len(data) % 32)
        offs.append(len(data))
        data += p
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 3, 0)
    for (nm, n, t), o in zip(infos, offs, strict=True):
        hdr += struct.pack("<Q", len(nm)) + nm + struct.pack("<IQIQ", 1, n, t, o)
    hdr += b"\x00" * (-len(hdr) % 32)
    src.write_bytes(hdr + data)
    t = gguf_read.read(str(src))["tensors"][1]
    assert (t["type_name"], t["nbytes"]) == ("Q5_0", 66)
    gp.pack(str(src), str(out), 64, None)
    gp.unpack(str(out), str(back))
    assert back.read_bytes() == src.read_bytes()


def test_older_type_numbers_unchanged():
    # containers written before 2026-11-04 name their types by these positions
    assert gp.TYPES[:6] == ["Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "TQ2_0"]


@pytest.mark.parametrize("B", [64, 256, 1000, 65535])
def test_encoding_step_is_bounded_and_whole_blocks(B):
    step = gp.symbol_step(B)
    assert step % B == 0
    assert step <= max(gp.MAX_STEP, B)


def test_stream_identical_with_a_small_step(monkeypatch):
    # the step must change memory only: same bytes with steps of a few blocks, and block lengths that cross them
    sym = skewed(1000 * 50 + 17, 9).astype(np.uint8)
    lengths = huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    whole = io.BytesIO()
    gp.encode_stream(whole, sym, lengths, 1000, {}, "x")
    monkeypatch.setattr(gp, "MAX_STEP", 3000)
    assert gp.symbol_step(1000) == 3000
    small = io.BytesIO()
    gp.encode_stream(small, sym, lengths, 1000, {}, "x")
    assert small.getvalue() == whole.getvalue()


def test_q8k_and_integer_types_read_and_stored_raw(tmp_path):
    # Q8_K (292 bytes per 256 weights), I8, I16, I32 (added 2026-11-14): sizes read right, the file restored.
    # Mutant: Q8_K given 290 bytes: fails (sizes and offsets disagree).
    import gguf_read

    rng = np.random.default_rng(4)
    src, out, back = tmp_path / "t.gguf", tmp_path / "t.gqz", tmp_path / "b.gguf"
    infos = [
        (b"q", 256, 15, 292),
        (b"i8", 10, 24, 10),
        (b"i16", 10, 25, 20),
        (b"i32", 10, 26, 40),
    ]
    data, offs = b"", []
    for _nm, _n, _t, nb in infos:
        data += b"\x00" * (-len(data) % 32)
        offs.append(len(data))
        data += rng.integers(0, 256, nb, dtype=np.uint8).tobytes()
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(infos), 0)
    for (nm, n, t, _nb), o in zip(infos, offs, strict=True):
        hdr += struct.pack("<Q", len(nm)) + nm + struct.pack("<IQIQ", 1, n, t, o)
    hdr += b"\x00" * (-len(hdr) % 32)
    src.write_bytes(hdr + data)
    ts = gguf_read.read(str(src))["tensors"]
    assert [(t["type_name"], t["nbytes"]) for t in ts] == [
        ("Q8_K", 292),
        ("I8", 10),
        ("I16", 20),
        ("I32", 40),
    ]
    gp.pack(str(src), str(out), 64, None)
    gp.unpack(str(out), str(back))
    assert back.read_bytes() == src.read_bytes()
