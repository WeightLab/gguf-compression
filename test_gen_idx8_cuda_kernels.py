"""The generated include of the idx8 kernels: the decoder unchanged, the fused kernel over F32. No GPU needed."""

from pathlib import Path

import pytest

import gen_idx8_cuda_kernels as g

K = Path(__file__).resolve().parent.parent / "idx8-kernels" / "cuda" / "kernels.py"


@pytest.fixture(scope="module")
def text():
    if not K.exists():
        pytest.fail(f"missing input {K}")
    return g.text(str(K))


def test_decoder_unchanged(text):
    src = g.source(str(K))
    i = src.index('extern "C" __global__ void decode_idx8_v3(')
    assert src[i : src.index("DECODE_V4(4)")] in text


def test_fused_is_f32(text):
    k = text[
        text.index("void fused_mmvf_idx8(") : text.index("void fused_mmvf_idx8_v4(")
    ]
    assert (
        "const float* __restrict__ xin, float* __restrict__ out, int passes, int n_tiles"
        in k
    )
    assert "out[rr] = y;" in k
    assert "tile += gridDim.x" in k
    assert "blockIdx.x * " not in k
    assert "unsigned short" not in k
    assert "table" not in k.split("{", 1)[0]


def test_fused_needs_the_rounding_it_removes():
    # a source without that output line must not pass silently
    src = 'extern "C" __global__ void fused_moe_idx8_v4(\n    extern __shared__ u8 smem[];\n        const unsigned short* x = xin + c0;\n        acc += acc2;\n// m4: idx8 + 4-bit mantissa'
    with pytest.raises(AssertionError):
        g.fused(src)


def test_v4_reads_sign_and_mantissa_before_the_decode(text):
    k = text[
        text.index("void fused_mmvf_idx8_v4(") : text.index("void fused_mmvf_idx8_v3(")
    ]
    assert k.index("svp[q] = ") < k.index("s_mlut[(u32)(buf >> 52)]")
    assert "sv = svp[k >> 3]" in k and "smb" not in k


def test_floor_kernel_decodes_nothing(text):
    k = text[text.index("void mmv_bf16(") : text.index("void fused_mmvf_idx8_f16(")]
    assert "buf" not in k and "lengths" not in k and "out[rr] = y;" in k


def test_v3_stages_little_and_keeps_the_tile_loop(text):
    k = text[text.index("void fused_mmvf_idx8_v3(") : text.index("void mmv_bf16(")]
    assert (
        "stride = 20" in k
        and "have -= 8" in k
        and "tile += gridDim.x" in k
        and "out[rr] = y;" in k
    )


def kernel(text, name, stop):
    return text[text.index(f"void {name}(") : text.index(f"void {stop}(")]


@pytest.mark.parametrize(
    "name,stop,g,stride",
    [
        ("fused_mmvf_idx8_v3g16", "fused_mmvf_idx8_v3g32", 16, 20),
        ("fused_mmvf_idx8_v3g32", "fused_mmvf_idx8_v5", 32, 36),
    ],
)
def test_groups_hold_group_plus_carry(text, name, stop, g, stride):
    k = kernel(text, name, stop)
    assert f"stride = {stride};" in k
    assert f"while (have < {g})" in k and f"k += {g}" in k
    assert f"*(u32*)row = *(const u32*)(row + {g});" in k
    # at most g - 1 + 3 symbols are held, and the carry reads 4 bytes at row + g
    assert g - 1 + 3 <= stride and g + 4 <= stride


def test_v3_group_8_is_still_the_default_form(text):
    k = kernel(text, "fused_mmvf_idx8_v3", "fused_mmvf_idx8_v3g16")
    assert "stride = 20;" in k and "while (have < 8)" in k and "row + 8" in k


def test_v5_has_no_stage_and_marks_exponent_zero(text):
    k = kernel(text, "fused_mmvf_idx8_v5", "mmv_bf16")
    assert "row[" not in k and "s_exp + tid" not in k
    assert "int n_tiles, int base)" in k
    assert "if (v == 0) pm |= 1u << have;" in k
    assert "ev[q >> 2] &= ~(0xFFu << (8 * (q & 3)))" in k
    # 7 held + 5 from an entry, 5 bits each, must fit the register
    assert (7 + 5) * 5 <= 64


def test_f16_order_restores_every_bit():
    # the stored 16-bit value of test_idx8_gguf.py's mapping, moved back as f16_order does it
    def order(w):
        return (w & 0xFC00FC00) | ((w & 0x007F007F) << 3) | ((w >> 7) & 0x00070007)

    for v in range(65536):
        stored = (v & 0xFC00) | ((v & 7) << 7) | ((v >> 3) & 0x7F)
        assert order(stored | stored << 16) == v | v << 16


def test_f16_kernels_convert_each_weight(text):
    k = text[text.index("void fused_mmvf_idx8_f16(") : text.index("void mmv_f16(")]
    assert k.count("f16_order(__byte_perm") == 2
    for w in ("f16_lo(w01)", "f16_hi(w01)", "f16_lo(w23)", "f16_hi(w23)"):
        assert k.count(w) == 1
    assert "__uint_as_float(w" not in k
    m = text[text.index("void mmv_f16(") :]
    assert "__uint_as_float(wv" not in m and m.count("f16_lo(wv.") == 2
