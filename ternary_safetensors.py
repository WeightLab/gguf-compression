"""Section 6's measurement (kq_measure.py, TQ2_0 path) on a ternary model stored as packed 2-bit safetensors (the
BitNet layout of transformers: a U8 tensor of shape [out / 4, in], value i of each byte (bits 2i, 2i + 1) holding row
i * out / 4 + r, codes 0, 1, 2 for -1, 0, +1; one BF16 ``weight_scale`` per tensor). Each ternary tensor is unpacked
to TQ2_0 codes in row-major order of [out, in] (as a TQ2_0 GGUF stores it) with its scale as every block's d, and
measured as kq_measure measures a TQ2_0 tensor. Writes kq_measure's JSON format (summary of the ternary tensors).

    python ternary_safetensors.py model.safetensors --out results/ternary2/kq_measure_NAME.json
"""

import argparse
import json
import struct
import time

import numpy as np

import kq_measure as kq

TYPES = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}


def header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def unpack(packed):
    """[out / 4, in] uint8 -> [out, in] codes 0..3 (3 must not occur)."""
    rows = packed.shape[0]
    out = np.empty((4 * rows, packed.shape[1]), np.uint8)
    for i in range(4):
        out[i * rows : (i + 1) * rows] = (packed >> (2 * i)) & 3
    return out


def bf16_to_f16(raw2):
    return np.frombuffer((np.frombuffer(raw2, "<u2").astype(np.uint32) << 16).tobytes(), "<f4").astype(np.float16)


def gguf_name(name):
    p = name.split(".")  # model.layers.N.self_attn.q_proj.weight
    return f"blk.{p[2]}.{TYPES[p[4]]}.weight"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", nargs="*", default=[])
    a = ap.parse_args()
    h, base = header(a.path)
    mm = np.memmap(a.path, np.uint8, "r")
    t0 = time.time()
    rows = []
    for name in sorted(k for k, v in h.items() if v["dtype"] == "U8"):
        v = h[name]
        s, e = v["data_offsets"]
        packed = np.asarray(mm[base + s : base + e]).reshape(v["shape"])
        sv = h[name.removesuffix(".weight") + ".weight_scale"]
        scale = bf16_to_f16(bytes(mm[base + sv["data_offsets"][0] : base + sv["data_offsets"][1]]))
        if scale.size != 1:
            raise SystemExit(f"{name}: {scale.size} scales, expected one")
        q = unpack(packed).reshape(-1)
        if q.size % 256:
            raise SystemExit(f"{name}: {q.size} weights, not a multiple of 256")
        f = {"q": q, "d": np.full(q.size // 256, scale[0], np.float16)}
        gname = gguf_name(name)
        r = {"name": gname, "type": "TQ2_0", **kq.measure("TQ2_0", f, gname in a.verify)}
        rows.append(r)
        c = r["trit_counts"]
        print(
            f"{gname:28s} {q.size:>12,d}  zeros {c[1] / q.size:.4f}  H(trit) {r['trit_entropy_bits'] / q.size:.4f}"
            f"  huff5 {r['q_huffman_bits'] / q.size:.4f}",
            flush=True,
        )
    summary = {"file": a.path.split("/")[-1], **kq.summarize(rows), "seconds": round(time.time() - t0, 1)}
    with open(a.out, "w") as fo:
        json.dump({"summary": summary, "tensors": rows}, fo, indent=1)
    print(json.dumps(summary["TQ2_0"], indent=1))


if __name__ == "__main__":
    main()
