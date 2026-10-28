"""Whole-file sizes for sections 6 and 7 on the same content (review 2026-10-28, E2): only the 168
TQ2_0 tensors coded, token_embd (Q6_K), F32 tensors and header unchanged, for every scheme; and
section 6 as first published (token_embd coded too) for reference. From the two JSON files; bytes
are ceil(bits / 8) of the coded tensors plus the unchanged rest.

    python ternary_wholefile.py > results/ternary/wholefile.txt
"""

import json
import math

FILE = 217_082_208  # bytes, results/gguf_layout_bitnet_TQ2_0.txt / model_sha256.txt
with open("results/ternary/kq_measure_bitnet_TQ2_0.json") as fh:
    kq = json.load(fh)["summary"]
with open("results/ternary/split.json") as fh:
    sp = json.load(fh)["summary"]
t, a = kq["TQ2_0"], kq["all"]
rest_tq2 = FILE - t["stored_bytes"]  # token_embd + F32 + header
rest_all = FILE - a["stored_bytes"]  # F32 + header
n = sp["weights"]
assert n == t["weights"], (n, t["weights"])
rows = [
    ("mask + signs + offsets per 256", sp["split256_bits_per_weight"] * n),
    ("mask + signs + offsets per 1024", sp["split1024_bits_per_weight"] * n),
]
for nbb in (32, 64, 256):
    rows.append((f"both streams coded, index per {nbb} bytes", sp[f"coded_both_index{nbb}_bits_per_weight"] * n))
for b in (64, 2048):
    rows.append((f"section 6, 5-trit Huffman, {b} groups per block", t[f"total_best{b}_bits_per_weight"] * n))
print(
    f"file {FILE} bytes; TQ2_0 tensors {t['tensors']}, {n} weights, {t['stored_bytes']} bytes; unchanged rest {rest_tq2}"
)
print("scheme | coded TQ2_0 bytes | file bytes | of original")
for name, bits in rows:
    b = math.ceil(bits / 8)
    print(f"{name} | {b} | {b + rest_tq2} | {100 * (b + rest_tq2) / FILE:.2f}%")
print(f"reference, section 6 as published (token_embd coded too; unchanged rest {rest_all}):")
for b in (64, 2048):
    x = a[f"total_best{b}_bytes"]
    print(
        f"section 6, all {a['tensors']} tensors, {b} groups | {x} | {x + rest_all} | {100 * (x + rest_all) / FILE:.2f}%"
    )
