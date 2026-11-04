"""ternary_safetensors.py: the unpacking against transformers' own BitNet packer (a fixture written with
transformers.integrations.bitnet.pack_weights, results/ternary2/bitnet_pack_fixture.npz), and the name mapping."""

import numpy as np

import ternary_safetensors as ts


def test_unpack_matches_transformers_packer():
    z = np.load("results/ternary2/bitnet_pack_fixture.npz")
    codes = ts.unpack(z["packed"])
    assert codes.shape == z["weights"].shape
    assert np.array_equal(codes.astype(np.int8) - 1, z["weights"])
    assert codes.max() <= 2


def test_names():
    assert ts.gguf_name("model.layers.7.self_attn.k_proj.weight") == "blk.7.attn_k.weight"
    assert ts.gguf_name("model.layers.12.mlp.down_proj.weight") == "blk.12.ffn_down.weight"


def test_bf16_scale():
    raw = np.array([0x3F80, 0x4040], "<u2").tobytes()  # 1.0 and 3.0 in bf16
    assert ts.bf16_to_f16(raw).tolist() == [1.0, 3.0]
