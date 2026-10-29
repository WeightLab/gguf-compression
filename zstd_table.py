"""Table of section 11: zstd on the whole file, per field (Z1, Z2), per GGUF byte range (Z3), and the
containers of section 10, % of each original file.

    python zstd_table.py > results/zstd_fields/table.txt
"""

import json
import re

STEMS = [
    "Llama-3.2-1B-Instruct-Q8_0",
    "Llama-3.2-1B-Instruct-Q6_K",
    "Llama-3.2-1B-Instruct-Q4_K_M",
    "Llama-3.2-1B-Instruct-IQ4_XS",
    "bitnet_b1_58-large-TQ2_0",
]
with open("results/zstd_split/zstd_split.txt") as fh:
    zs = fh.read()
print(
    "file | whole -3 | whole -19 | Z1 -3 | Z1 -19 | Z2 -3 | Z2 -19 | Z3 -3 | Z3 -19 | container B=64 | B=256 | B=256 without indexes"
)
for s in STEMS:
    whole = {lv: re.search(rf"{re.escape(s)}\.gguf whole \((\d+) bytes\) zstd -{lv}: (\d+)", zs) for lv in (3, 19)}
    with open(f"results/zstd_fields/{s}.json") as fh:
        z = json.load(fh)
    with open(f"results/zstd_fields/{s}_ranges.json") as fh:
        r = json.load(fh)
    size = z["original_bytes"]
    pc = {}
    for B in (64, 256):
        with open(f"results/container/pack_{s}_B{B}.json") as fh:
            pc[B] = json.load(fh)
    idx = sum(v for t in pc[256]["tensors"] for k, v in t.items() if k.endswith("_index_bytes"))
    cells = [100 * int(whole[lv].group(2)) / int(whole[lv].group(1)) for lv in (3, 19)]
    cells += [100 * z[f"level{lv}"][f"Z{i}_fraction"] for i in (1, 2) for lv in (3, 19)]
    cells += [100 * r[f"level{lv}"]["Z3_fraction"] for lv in (3, 19)]
    cells += [100 * pc[B]["summary"]["fraction_of_original"] for B in (64, 256)]
    cells += [100 * (pc[256]["summary"]["packed_bytes"] - idx) / size]
    print(s + " | " + " | ".join(f"{c:.2f}" for c in cells))
