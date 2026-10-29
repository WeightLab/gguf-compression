"""Z1 (zstd per field, section 11) against the B = 256 container with and without its indexes: the
container's bytes minus every q and metadata index (what random access costs), per file.

    python zstd_vs_container.py > results/zstd_fields/zstd_vs_container.txt
"""

import json

STEMS = [
    "Llama-3.2-1B-Instruct-Q8_0",
    "Llama-3.2-1B-Instruct-Q6_K",
    "Llama-3.2-1B-Instruct-Q4_K_M",
    "Llama-3.2-1B-Instruct-IQ4_XS",
    "bitnet_b1_58-large-TQ2_0",
]
print("file | Z1 -19 % | container B=256 % | its indexes (points) | container without indexes % | Z1 - that (points)")
for s in STEMS:
    with open(f"results/zstd_fields/{s}.json") as fh:
        z = json.load(fh)
    with open(f"results/container/pack_{s}_B256.json") as fh:
        p = json.load(fh)
    size = p["summary"]["original_bytes"]
    idx = sum(v for r in p["tensors"] for k, v in r.items() if k.endswith("_index_bytes"))
    c = p["summary"]["packed_bytes"]
    z1 = z["level19"]["Z1_bytes"]
    print(
        f"{s} | {100 * z1 / size:.4f} | {100 * c / size:.4f} | {100 * idx / size:.4f} | {100 * (c - idx) / size:.4f}"
        f" | {100 * (z1 - (c - idx)) / size:+.4f}"
    )
