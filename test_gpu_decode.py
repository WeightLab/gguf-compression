"""Tests of the GPU decoder on the first OpenCL device (pocl on a CPU here), or with GQZ_BACKEND=cupy on the
first CUDA/HIP device: every
tensor type with coded, raw and constant metadata, both index forms with escapes and short last blocks,
and a whole synthetic GGUF at several B, against the original bytes and gguf_pack's CPU decoder.
Needs pyopencl; without it the tests print SKIP and fail (NORMS 5.2: a missing input is a failure).
Run: python -m pytest test_gpu_decode.py -q"""

import io
import os

import numpy as np
import pytest

import gguf_pack as gp
import kquants
from test_gguf_pack import fields_of, skewed, tensor_bytes, tiny_gguf

try:
    import gpu_decode as gd

    BE = gd.Cupy(0) if os.environ.get("GQZ_BACKEND") == "cupy" else gd.OpenCL(0)
except Exception as e:  # noqa: BLE001
    print(f"SKIP: no OpenCL device ({e})")
    BE = None


VERSIONS = [(1, None), (2, None), (3, None), (5, None)] + [(4, k) for k in gd.V4]


@pytest.fixture(params=VERSIONS, ids=[f"v{v}" + (f"-{k}" if k else "") for v, k in VERSIONS])
def version(request):
    """Kernel version (gpu_decode --kernels) and v4 candidate; v2 decodes B > 256 with v1's decode kernel."""
    v, k = request.param
    if BE is not None:
        BE.version = v
        BE.v4 = k
    return v


def need():
    if BE is None:
        pytest.fail("no OpenCL device: install pyopencl and pocl-binary-distribution (or a GPU driver)")


@pytest.mark.parametrize("kind", gp.TYPES)
@pytest.mark.parametrize("meta", ["few", "many", "one"])
def test_tensor(kind, meta, version):
    need()
    nblk = 8 * 64 * 8 + 5 if gp.PER_BLOCK[kind] <= 32 else 64 * 8 + 3
    want = tensor_bytes(kind, fields_of(kind, nblk, 7, meta))
    unpacked = kquants.UNPACK[kind](np.frombuffer(want, np.uint8))
    for B in (64, 256, 1000):
        f = io.BytesIO()
        gp.encode_tensor(f, kind, unpacked, B, {})
        f.seek(0)
        assert gd.device_tensor(BE, f, B)[2] == want, (kind, meta, B)


def test_stream_with_escapes_and_fixed_form(version):
    need()
    rng = np.random.default_rng(4)
    # a stream whose block lengths spread past 255 bits: rare blocks of long codes force escapes (idx8 form)
    for spread in (False, True):
        # equal blocks (fixed form, width 1), or skewed with three blocks of long codes (escapes)
        sym = skewed(64 * 500 + 7, 9, 200) if spread else np.tile(np.arange(64), 501)[: 64 * 500 + 7]
        if spread:  # three blocks of rare symbols (200-255, a few occurrences each): long codes
            sym[rng.choice(500, 3, replace=False)[:, None] * 64 + np.arange(64)] = (
                200 + np.arange(192).reshape(3, 64) % 56
            )
        lengths = gp.huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
        f, acct = io.BytesIO(), {}
        gp.encode_stream(f, sym.astype(np.uint8), lengths, 64, acct, "x")
        f.seek(0)
        out = BE.down(gd.device_stream(BE, f, len(sym), lengths, 64), len(sym), np.uint16)
        assert np.array_equal(out, sym), spread
        assert acct["x_index_form"] == (0 if spread else 1)
        assert (int(lengths.max()) > gd.LUT_BITS) == spread  # the canonical path beyond the window table
        bb = gp.block_bits(sym.astype(np.uint8), lengths, 64)[:-1]
        assert ((bb - bb.min()) >= 255).any() == spread  # escapes only in the spread case


def test_stream_of_long_codes(version):
    # whole work-groups of blocks made only of rare symbols with 20-bit codes: a chunk then needs more stream words
    # than decode6 copies to local memory, so its fallback reads from global memory run (2026-11-04: a mutant of that
    # path survived every other test)
    need()
    # a prefix code given by its lengths: 0-6 three bits, 7-11 four to eight, 12-255 twenty (32 symbols: 640 bits, more
    # than the 16 words decode6_32 copies; 16 symbols: 320 bits, more than decode6_16's 8)
    lengths = np.array([3] * 7 + [4, 5, 6, 7, 8] + [20] * 244, np.int64)
    assert (2.0**-lengths).sum() <= 1
    rng = np.random.default_rng(5)
    common = rng.integers(0, 12, 64 * 64 * 6)
    rare = np.tile(np.arange(12, 256), 64 * 64 * 2 // 244 + 1)[: 64 * 64 * 2]  # two work-groups of 20-bit codes
    sym = np.concatenate([common[: 64 * 64 * 3], rare, common[64 * 64 * 3 :]]).astype(np.uint8)
    for B in (64, 256):
        f, acct = io.BytesIO(), {}
        gp.encode_stream(f, sym, lengths, B, acct, "x")
        f.seek(0)
        out = BE.down(gd.device_stream(BE, f, len(sym), lengths, B), len(sym), np.uint16)
        assert np.array_equal(out, sym), B


@pytest.mark.parametrize("n", [64 * 40, 64 * 33 + 17])
def test_wide_stream(monkeypatch, n, version):
    # a stream written wide (u64 offsets) by lowering the limit; the device path must read the flag
    need()
    sym = skewed(n, 3)
    lengths = gp.huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    monkeypatch.setattr(gp, "WIDE", 0)
    f, acct = io.BytesIO(), {}
    gp.encode_stream(f, sym.astype(np.uint8), lengths, 64, acct, "x")
    assert acct["x_index_wide"]
    f.seek(0)
    assert np.array_equal(BE.down(gd.device_stream(BE, f, n, lengths, 64), n, np.uint16), sym)


def test_idx_starts_past_u32(version):
    # offsets and a short block's start past 2^32 through the kernel (no stream that long is needed)
    need()
    bb = (np.full(70, 1 << 30) + np.arange(70)).astype(np.int64)
    mn = int(bb.min())
    w = int(bb.max() - mn).bit_length()
    fields = gp.pack_fixed(bb - mn, w)
    so = (np.cumsum(bb) - bb)[:: gp.SUPER].astype(np.uint64)
    tail = int(bb.sum())
    starts = BE.empty(71, np.uint64)
    BE.run(
        "idx_starts",
        71,
        BE.u32(1),
        BE.u32(mn),
        BE.up(np.frombuffer(fields + gd.PAD, np.uint8)),
        BE.u32(w),
        BE.up(np.zeros(2, np.uint32)),
        BE.u32(0),
        BE.up(so),
        BE.u64(70),
        BE.u32(1),
        BE.u64(tail),
        starts,
    )
    assert np.array_equal(BE.down(starts, 71, np.uint64), np.r_[np.cumsum(bb) - bb, tail].astype(np.uint64))


@pytest.mark.parametrize("B", [64, 256, 1000])
def test_file(tmp_path, B, version):
    need()
    src, gqz, back = tmp_path / "t.gguf", tmp_path / "t.gqz", tmp_path / "b.gguf"
    tiny_gguf(src, np.random.default_rng(1))
    gp.pack(str(src), str(gqz), B, None)
    r = gd.restore(str(gqz), str(back), BE, check_cpu=True)
    assert back.read_bytes() == src.read_bytes()
    assert all(x["equal_to_cpu"] for x in r["rows"])


@pytest.mark.parametrize(
    "B,k,kernel",
    [
        (64, 256, "decode7_16r"),
        (32, 4, "decode7_16r"),
        (256, 256, "decode7_64"),
        (1000, 256, "decode7_64"),
        (256, 4, "decode7_32"),
        (1000, 4, "decode7_32"),
    ],
)
def test_v5_runs_the_kernel_of_its_stream(B, k, kernel):
    # B and code length (k symbols, uniform: log2 k bits per symbol), read from what the backend ran
    need()
    BE.version, BE.v4 = 5, None
    BE.per_kernel.clear()
    sym = np.random.default_rng(5).integers(0, k, B * 40 + 7)
    lengths = gp.huffman_lengths(np.bincount(sym, minlength=256), maxlen=gp.CAP)
    f = io.BytesIO()
    gp.encode_stream(f, sym.astype(np.uint8), lengths, B, {}, "x")
    f.seek(0)
    assert np.array_equal(BE.down(gd.device_stream(BE, f, len(sym), lengths, B), len(sym), np.uint16), sym)
    assert {x for x in BE.per_kernel if x.startswith("decode")} == {kernel}


def test_default_kernel_version_is_v5():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, gd.__file__, "--help"], capture_output=True, text=True, check=True)
    assert "v5: decode7" in r.stdout
    assert gd.default_kernels() == 5
