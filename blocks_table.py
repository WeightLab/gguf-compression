"""Table of index cost and whole-file size per index block size, from
results/blocks/kq_measure_*.json (kq_measure.py output) and the file sizes in models/.

    python blocks_table.py > results/blocks/table.txt
"""

import json
import os

M = "models/Llama-3.2-1B-Instruct-%s.gguf"
for t in ["Q8_0", "Q6_K", "Q4_K_M", "IQ4_XS"]:
    with open(f"results/blocks/kq_measure_{t}.json") as fh:
        r = json.load(fh)
    s, rows = r["summary"]["all"], r["tensors"]
    size = os.path.getsize(M % t)
    other = size - s["stored_bytes"]  # header and F32 tensors, unchanged
    print(f"== {t}: file {size} bytes, header+F32 {other}, stored {s['stored_bits_per_weight']:.4f} bits/weight")
    for b in (64, 256, 512, 1024, 2048):
        rng = max(x[f"index{b}_block_bits_range"] for x in rows)
        tb = s[f"total_best{b}_bytes"] + other
        print(
            f"B={b:5d} idx8 8-bit: {s[f'index{b}_bits_per_weight']:.4f} bits/w, {s[f'index{b}_escapes']} escapes"
            f" in {s[f'index{b}_tensors_with_escapes']} tensors | fixed width: {s[f'index{b}_fixed_bits_per_weight']:.4f}"
            f" bits/w, width <= {s[f'index{b}_fixed_width_max']} | range max {rng} bits"
            f" | total (better index) {s[f'total_best{b}_bits_per_weight']:.4f} bits/w, file {tb} = {100 * tb / size:.2f}%"
        )
