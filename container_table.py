"""Table of section 10: every file's written GQZ2 container at B = 64 and 256 against the section 8
estimate and zstd, with time and peak RSS, from results/container/ and results/zstd_split/.

    python container_table.py > results/container/table.txt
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


def zstd_whole(stem, lvl):
    m = re.search(rf"{re.escape(stem)}\.gguf whole \((\d+) bytes\) zstd -{lvl}: (\d+) bytes", zs)
    return int(m.group(2)) / int(m.group(1))


print(
    "file | B | written bytes | % of original | estimate % | written - estimate (points) | zstd -3 % | zstd -19 %"
    " | identical | pack s / peak RSS GB | unpack s / peak RSS GB"
)
for stem in STEMS:
    for B in (64, 256):
        with open(f"results/container/pack_{stem}_B{B}.json") as fh:
            s = json.load(fh)["summary"]
        with open(f"results/container/compare_{stem}_B{B}.txt") as fh:
            est = float(re.search(r"estimate .*= ([\d.]+)%", fh.read()).group(1))
        with open(f"results/container/run_{stem}_B{B}.log") as fh:
            log = fh.read()
        pk = re.search(r"pack: ([\d.]+) s wall.*peak RSS (\d+) KB", log)
        up = re.search(r"unpack: ([\d.]+) s wall.*peak RSS (\d+) KB", log)
        h = re.findall(r"^([0-9a-f]{64})  ", log, re.MULTILINE)
        same = "yes" if len(h) == 2 and h[0] == h[1] and "cmp: identical" in log else "NO"
        pct = 100 * s["packed_bytes"] / s["original_bytes"]
        print(
            f"{stem} | {B} | {s['packed_bytes']} | {pct:.4f} | {est:.4f} | {pct - est:.4f} | "
            f"{100 * zstd_whole(stem, 3):.2f} | {100 * zstd_whole(stem, 19):.2f} | {same} | "
            f"{float(pk.group(1)):.0f} / {int(pk.group(2)) / 1e6:.2f} | {float(up.group(1)):.0f} / {int(up.group(2)) / 1e6:.2f}"
        )
