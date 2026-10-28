"""Like-for-like whole-file table (review 2026-10-28, E1): the idx8-style estimate with the header
compressed by zstd at the same level as the zstd baseline, against zstd on the whole file and the
coded tensor data against zstd on the tensor data alone. From results/zstd_split/zstd_split.txt
(zstd 1.5.7) and the section 4 / section 6 JSON files. Estimated: coded sizes are code lengths, the
F32 tensors stay raw, and the header is assumed to compress alone as it does inside the file.

    python zstd_split_table.py > results/zstd_split/table.txt
"""

import json
import re

SIZES = {}
with open("results/zstd_split/zstd_split.txt") as fh:
    lines = fh.read().splitlines()
for line in lines:
    m = re.match(r"(\S+)\.gguf (header|data|whole) \((\d+) bytes\) zstd -(\d+): (\d+) bytes", line)
    if m:
        f, part, n, lvl, out = m.groups()
        SIZES[(f, part, int(lvl))] = (int(n), int(out))

FILES = [
    (f"Llama-3.2-1B-Instruct-{t}", f"results/blocks/kq_measure_{t}.json", (64, 256, 2048))
    for t in ("Q8_0", "Q6_K", "Q4_K_M", "IQ4_XS")
]
FILES.append(("bitnet_b1_58-large-TQ2_0", "results/ternary/kq_measure_bitnet_TQ2_0.json", (64, 256, 2048)))
for f, js, blocks in FILES:
    with open(js) as fh:
        s = json.load(fh)["summary"]["all"]
    size = SIZES[(f, "whole", 3)][0]
    header = SIZES[(f, "header", 3)][0]
    data = size - header
    f32 = size - header - s["stored_bytes"]  # tensors not coded, inside the data region
    print(f"== {f}: file {size}, header {header}, tensor data {data} (of it {f32} not coded)")
    for lvl in (3, 19):
        if (f, "whole", lvl) not in SIZES:
            print(f"  zstd -{lvl}: not measured")
            continue
        zh, zd, zw = (SIZES[(f, p, lvl)][1] for p in ("header", "data", "whole"))
        print(
            f"  zstd -{lvl}: whole {zw} = {100 * zw / size:.2f}%; header {zh}; tensor data {zd} = {100 * zd / data:.2f}% of the data"
        )
        for b in blocks:
            coded = s[f"total_best{b}_bytes"] + f32
            est = coded + zh
            print(
                f"    B = {b}: idx8-style with header zstd -{lvl}: {est} = {100 * est / size:.2f}% of the file"
                f" ({100 * (zw - est) / size:+.2f} points against zstd -{lvl} whole); tensor data coded {coded} ="
                f" {100 * coded / data:.2f}% of the data (zstd -{lvl}: {100 * zd / data:.2f}%)"
            )
