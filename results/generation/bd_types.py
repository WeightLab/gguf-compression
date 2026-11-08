"""Time per byte of each weight type in generation, from llama-gqz-prof's node profile (GGML_CUDA_PROF=1), RESULTS.md section 60.

Reads prof_<key>.err of run_bd.sh; takes the gen0 phase, products (MUL_MAT, MUL_MAT_ID) with one column (rows1=1, or n_used for
MUL_MAT_ID's down product). Bytes read per node: rows x columns x bits per weight / 8, times the experts used per token for
MUL_MAT_ID. A node fused with others (fusedN, N > 1: llama.cpp's gate+up+GLU fusion) counts the weights of N - 1 products of the
same shape and type (estimated: the profile names only the first). Prints, per file and type: share of product bytes, ns per KB,
and that over the file's fastest type with at least 5% of the bytes.

    python3 bd_types.py DIR
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

# bits per weight of the GGUF types (ggml type size / block size)
BPW = {
    "q4_0": 4.5,
    "q4_1": 5.0,
    "q5_0": 5.5,
    "q5_1": 6.0,
    "q8_0": 8.5,
    "q2_K": 2.625,
    "q3_K": 3.4375,
    "q4_K": 4.5,
    "q5_K": 5.5,
    "q6_K": 6.5625,
    "iq4_xs": 4.25,
    "iq4_nl": 4.5,
    "bf16": 16.0,
    "f16": 16.0,
    "f32": 32.0,
}
# experts used per token (config of each model)
N_USED = {"gr_q4km": 8, "gr_q8": 8}

LINE = re.compile(
    r"PROF gen0 node (MUL_MAT(?:_ID)?) (\S+) fused(\d+) src0=(\S+) (\d+)x(\d+) rows1=(\d+) .*n=(\d+) us=(\d+)"
)


def main(d: Path) -> None:
    for f in sorted(d.glob("prof_*.err")):
        key = f.stem[5:]
        by = defaultdict(lambda: [0.0, 0.0])  # type -> bytes, us
        for line in f.read_text(errors="replace").splitlines():
            m = LINE.search(line)
            if not m:
                continue
            op, _name, fused, typ, ne0, ne1, rows1, n, us = m.groups()
            if typ not in BPW:
                print(f"{key}: unknown type {typ}, skipped")
                continue
            per = int(ne0) * int(ne1) * BPW[typ] / 8
            if op == "MUL_MAT_ID":
                per *= N_USED.get(key, 1)
            elif int(rows1) != 1:
                continue
            k = max(1, int(fused) - 1) if int(fused) > 1 else 1
            by[typ][0] += per * k * int(n)
            by[typ][1] += int(us)
        total = sum(b for b, _ in by.values())
        if not total:
            print(f"{key}: no products found")
            continue
        rate = {t: us * 1e3 / (b / 1e3) for t, (b, us) in by.items() if b}  # ns per KB
        big = [t for t, (b, _) in by.items() if b / total >= 0.05]
        best = min(rate[t] for t in big)
        for t, (b, us) in sorted(by.items(), key=lambda kv: -kv[1][0]):
            print(
                f"{key} {t}: {100 * b / total:.1f}% of bytes, {us / 1e3:.2f} ms, {rate[t]:.2f} ns/KB, {rate[t] / best:.3f}x the best{'' if t in big else ' (under 5%)'}"
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
