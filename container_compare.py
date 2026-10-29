"""The written container (gguf_pack.py) against the size model of sections 4, 6 and 8, part by part: q
and coded metadata streams against the model's Huffman bits, the q index against the model's best index,
the metadata index (not in the model), and the whole file against the section 8 estimate.

    python container_compare.py results/container/pack_X_B64.json > results/container/compare_X_B64.txt
"""

import json
import math
import re
import sys

with open(sys.argv[1]) as fh:
    pk = json.load(fh)
s, rows = pk["summary"], pk["tensors"]
B = s["block"]
stem = s["file"][: -len(".gguf")]
m = re.match(r"Llama-3.2-1B-Instruct-(\S+)", stem)
mj = f"results/blocks/kq_measure_{m.group(1)}.json" if m else "results/ternary/kq_measure_bitnet_TQ2_0.json"
with open(mj) as fh:
    km = json.load(fh)
model = {r["name"]: r for r in km["tensors"]}
with open("results/zstd_split/zstd_split.txt") as fh:
    zh = next(
        int(x.group(1))
        for x in (re.search(rf"{re.escape(stem)}\.gguf header \(\d+ bytes\) zstd -3: (\d+)", y) for y in fh)
        if x
    )

w = sum(r["weights"] for r in rows)
dq = dm = 0
qi_model = qi_real = mi_real = m_vals = 0
modes = {0: 0, 1: 0, 2: 0}
for r in rows:
    mr = model[r["name"]]
    dq = max(dq, abs(r["q_stream_bits"] + r["q_table_model_bits"] - mr["q_huffman_bits"]))
    qi_model += mr[f"index{B}_best_bits"]
    qi_real += 8 * r["q_index_bytes"]
    for k in [x[: -len("_mode")] for x in r if x.endswith("_mode") and x != "q_mode"]:
        modes[r[f"{k}_mode"]] += 1
        if r[f"{k}_mode"] == 1:
            dm = max(dm, abs(r[f"{k}_stream_bits"] + r[f"{k}_table_model_bits"] - mr[f"{k}_huffman_bits"]))
            mi_real += 8 * r[f"{k}_index_bytes"]
            m_vals += r[f"{k}_values"]
size = s["original_bytes"]
sa = km["summary"]["all"]
estimate = sa[f"total_best{B}_bytes"] + (size - s["header_bytes"] - sa["stored_bytes"]) + zh
types = sorted({r["type"] for r in rows})
print(
    f"{s['file']} ({s['format']}), B = {B}, metadata index every {s['d_block']} values; {len(rows)} tensors ({', '.join(types)}), {w} weights"
)
print(f"written file: {s['packed_bytes']} bytes = {100 * s['packed_bytes'] / size:.4f}% of {size}")
print(f"section 8 estimate (header zstd -3 CLI {zh} B): {estimate} bytes = {100 * estimate / size:.4f}%")
print(
    f"written - estimate: {s['packed_bytes'] - estimate} bytes = {100 * (s['packed_bytes'] - estimate) / size:.4f} points"
)
print(f"header: zstd module {s['header_zstd_bytes']} B against CLI {zh} B ({s['header_zstd_bytes'] - zh:+d})")
print(f"q stream + table against the model's q Huffman bits: largest difference {dq} bits per tensor")
print(f"coded metadata stream + table against the model's Huffman bits: largest difference {dm} bits per field")
print(
    f"q index: written {qi_real} bits, model {qi_model} bits ({qi_real - qi_model:+d}, {(qi_real - qi_model) / w:.6f} bits/weight)"
)
print(
    f"metadata index (not in the model): {mi_real} bits = {mi_real / w:.6f} bits/weight = {math.ceil(mi_real / 8)} bytes;"
    f" {m_vals} indexed values, {mi_real / m_vals if m_vals else 0:.4f} bits per value"
)
print(f"metadata fields: coded {modes[1]}, raw {modes[0]}, constant {modes[2]}")
print(f"longest q code {max(r['q_max_code'] for r in rows)} (cap {s['cap']})")
print(f"pack time {s['seconds']} s")
