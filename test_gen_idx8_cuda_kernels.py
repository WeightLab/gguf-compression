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
    k = text[text.index("void mmv_bf16(") :]
    assert "buf" not in k and "lengths" not in k and "out[rr] = y;" in k


def test_v3_stages_little_and_keeps_the_tile_loop(text):
    k = text[text.index("void fused_mmvf_idx8_v3(") : text.index("void mmv_bf16(")]
    assert (
        "stride = 20" in k
        and "have -= 8" in k
        and "tile += gridDim.x" in k
        and "out[rr] = y;" in k
    )
