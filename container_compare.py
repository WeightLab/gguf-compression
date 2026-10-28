"""The written container (gguf_pack.py) against the size model of sections 4 and 8, part by part:
q and d streams against the model's Huffman bits, the q index against the model's best index, the d
index (not in the model), and the whole file against the section 8 estimate.

    python container_compare.py results/container/pack_Q8_0_B64.json > results/container/compare_Q8_0_B64.txt
"""

import json
import math
import re
import sys

with open(sys.argv[1]) as fh:
    pk = json.load(fh)
s, rows = pk["summary"], pk["tensors"]
B = s["block"]
t = re.match(r"Llama-3.2-1B-Instruct-(\S+)\.gguf", s["file"]).group(1)
with open(f"results/blocks/kq_measure_{t}.json") as fh:
    km = json.load(fh)
model = {r["name"]: r for r in km["tensors"]}
with open("results/zstd_split/zstd_split.txt") as fh:
    zh = next(
        int(m.group(1)) for m in (re.search(rf"{t}\.gguf header \(\d+ bytes\) zstd -3: (\d+)", x) for x in fh) if m
    )

w = sum(r["weights"] for r in rows)
dq = dd = 0
qi_model = qi_real = di_real = 0
for r in rows:
    m = model[r["name"]]
    dq = max(dq, abs(r["q_stream_bits"] + 5 * 256 - m["q_huffman_bits"]))
    if r["d_mode"] == 1:
        dd = max(dd, abs(r["d_stream_bits"] + 21 * r["d_distinct"] - m["d_huffman_bits"]))
        di_real += 8 * r["d_index_bytes"]
    qi_model += m[f"index{B}_best_bits"]
    qi_real += 8 * r["q_index_bytes"]
size = s["original_bytes"]
sa = km["summary"]["all"]
estimate = sa[f"total_best{B}_bytes"] + (size - s["header_bytes"] - sa["stored_bytes"]) + zh
print(f"{s['file']}, B = {B}, d index every {s['d_block']} values; {len(rows)} Q8_0 tensors, {w} weights")
print(f"written file: {s['packed_bytes']} bytes = {100 * s['packed_bytes'] / size:.4f}% of {size}")
print(f"section 8 estimate (header zstd -3 CLI {zh} B): {estimate} bytes = {100 * estimate / size:.4f}%")
print(
    f"written - estimate: {s['packed_bytes'] - estimate} bytes = {100 * (s['packed_bytes'] - estimate) / size:.4f} points"
)
print(f"header: zstd module {s['header_zstd_bytes']} B against CLI {zh} B ({s['header_zstd_bytes'] - zh:+d})")
print(f"q stream + 1280-bit table against the model's q Huffman bits: largest difference {dq} bits per tensor")
print(f"d stream + 21 bits per distinct value against the model's d Huffman bits: largest difference {dd} bits")
print(
    f"q index: written {qi_real} bits, model {qi_model} bits ({qi_real - qi_model:+d}, {(qi_real - qi_model) / w:.6f} bits/weight)"
)
print(f"d index (not in the model): {di_real} bits = {di_real / w:.6f} bits/weight = {math.ceil(di_real / 8)} bytes")
print(
    f"d mode coded in {sum(r['d_mode'] == 1 for r in rows)} of {len(rows)} tensors; q index form fixed in "
    f"{sum(r['q_index_form'] == 1 for r in rows)}, idx8 in {sum(r['q_index_form'] == 0 for r in rows)}"
)
print(
    f"longest q code {max(r['q_max_code'] for r in rows)}, longest d code "
    f"{max(r.get('d_max_code', 0) for r in rows)} (cap {s['cap']})"
)
print(f"pack time {s['seconds']} s")
