"""Table of RESULTS section 24 (PREDICTIONS TT1-TT4, TT6): the ternary tensors of five models, trained ternary from
scratch or converted from full precision, measured with section 6's code (kq_measure.py JSON; the safetensors through
ternary_safetensors.py). Writes results/ternary2/table.{txt,json}."""

import json
import statistics as st

MODELS = [  # name, group, JSON
    ("bitnet_b1_58-large (0.7 B)", "scratch", "results/ternary/kq_measure_bitnet_TQ2_0.json"),
    ("BitNet b1.58 2B4T", "scratch", "results/ternary2/kq_measure_bitnet-2b4t-tq2_0.json"),
    ("Falcon-E-1B-Base", "scratch", "results/ternary2/kq_measure_falcon-e-1b-base.json"),
    ("Falcon3-1B-Instruct-1.58bit", "converted", "results/ternary2/kq_measure_falcon3-1b-instruct-1.58bit.json"),
    ("Llama3-8B-1.58-100B-tokens", "converted", "results/ternary2/kq_measure_llama3-8b-1.58-tq2_0.json"),
]
TYPES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def tensor_type(name):
    return next((t for t in TYPES if f".{t}." in name), "other")


def model_row(path):
    with open(path) as f:
        d = json.load(f)
    rows = [r for r in d["tensors"] if r["type"] == "TQ2_0"]
    w = sum(r["weights"] for r in rows)
    c = [sum(r["trit_counts"][i] for r in rows) for i in range(3)]
    s = d["summary"]["TQ2_0"]
    out = {
        "tensors": len(rows),
        "weights": w,
        "minus_zero_plus": [x / w for x in c],
        "trit_entropy": sum(r["trit_entropy_bits"] for r in rows) / w,
        "trit_huffman": sum(r["trit_huffman_bits"] for r in rows) / w,
        "group5_entropy": sum(r["q_entropy_bits"] for r in rows) / w,
        "group5_huffman": s["q_huffman_bits_per_weight"],
        "d_coded": s["metadata_coded_bits_per_weight"],
    }
    for b in (64, 256, 2048):
        out[f"total_best{b}"] = s[f"total_best{b}_bits_per_weight"]
    z = [r["trit_counts"][1] / r["weights"] for r in rows]
    out["zeros_per_tensor_min_median_max"] = [min(z), st.median(z), max(z)]
    out["zeros_median_by_type"] = {
        t: st.median(r["trit_counts"][1] / r["weights"] for r in rows if tensor_type(r["name"]) == t)
        for t in TYPES
        if any(tensor_type(r["name"]) == t for r in rows)
    }
    out["highest_zero_type"] = max(out["zeros_median_by_type"], key=out["zeros_median_by_type"].get)
    return out


def main():
    res = {name: {"group": g, **model_row(p)} for name, g, p in MODELS}
    L = ["ternary tensors only; bits per ternary weight (TQ2_0 stores 2.0625, TQ1_0 1.6875)", ""]
    L.append(
        "model | group | weights | -1 / 0 / +1 | H(trit) | 5-trit H / Huffman | coded, index 64 / 256 / 2048 groups"
        " | zeros per tensor min / median / max | type with most zeros"
    )
    for name, r in res.items():
        m, z, p = r["minus_zero_plus"]
        lo, md, hi = r["zeros_per_tensor_min_median_max"]
        L.append(
            f"{name} | {r['group']} | {r['weights']:,} | {m:.4f} / {z:.4f} / {p:.4f} | {r['trit_entropy']:.4f} | "
            f"{r['group5_entropy']:.4f} / {r['group5_huffman']:.4f} | {r['total_best64']:.4f} / "
            f"{r['total_best256']:.4f} / {r['total_best2048']:.4f} | {lo:.3f} / {md:.3f} / {hi:.3f} | "
            f"{r['highest_zero_type']}"
        )
    L += ["", "median share of zeros by tensor type"]
    L.append("model | " + " | ".join(TYPES))
    for name, r in res.items():
        L.append(name + " | " + " | ".join(f"{r['zeros_median_by_type'].get(t, float('nan')):.3f}" for t in TYPES))
    L += ["", "coded (index every 256 groups) / TQ2_0 and / TQ1_0"]
    for name, r in res.items():
        L.append(f"{name}: {r['total_best256'] / 2.0625:.4f} / {r['total_best256'] / 1.6875:.4f}")
    text = "\n".join(L)
    print(text)
    with open("results/ternary2/table.txt", "w") as f:
        f.write(text + "\n")
    with open("results/ternary2/table.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
