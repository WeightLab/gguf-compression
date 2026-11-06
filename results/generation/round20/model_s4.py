"""Model S4 of PREDICTIONS.md from the static tables: warps x instructions per warp / (I / 64), for threads 64 against threads 256, by file type and tile J.

python3 model_s4.py directory_of_tsv
"""

import csv
import sys

d = sys.argv[1]


def load(v):
    out = {}
    for name, key in (
        ("frames", "instructions"),
        ("static", "regs"),
        ("static", "text_bytes"),
    ):
        with open(f"{d}/{name}_{v}.tsv") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["kernel"] == "mul_mat_q" and "ELb0E" in r["args"]:
                    k = (int(r["type"]), int(r["args"].split("E")[0][2:]))
                    out.setdefault(k, {})[key] = int(r[key])
                    if name == "frames":
                        out[k]["stack"] = int(r["STL"]) + int(r["LDL"])
    return out


a, b = load("t64"), load("tbl")
print("type J model(t64/tbl) regs stack code_KiB")
for t in (8, 12, 14):
    for j in (8, 16, 32):
        x, y = a[(t, j)], b[(t, j)]
        print(
            t,
            j,
            f"{2 * x['instructions'] / (8 * y['instructions']):.3f}",
            x["regs"],
            x["stack"],
            x["text_bytes"] // 1024,
        )
