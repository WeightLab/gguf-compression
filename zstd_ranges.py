"""Variant Z3 of the format-aware zstd baseline (PREDICTIONS.md, note of 2026-10-29): one zstd stream per
(type, byte range of the GGUF block), every block's range concatenated in file order, the values left in
GGUF's own packing. Header at the same level, F32 tensors and padding raw, 8 bytes per stream for its length.

    python zstd_ranges.py FILE.gguf --levels 3 19 --out results/zstd_fields/X_ranges.json
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np

import gguf_read
from zstd_fields import LENGTH_BYTES, Zstd

BLOCK_BYTES = {"Q8_0": 34, "Q6_K": 210, "Q4_K": 144, "Q5_K": 176, "IQ4_XS": 136, "TQ2_0": 66}
RANGES = {  # name -> (start, end) in the block, ggml-common.h layouts (kquants.py)
    "Q8_0": {"d": (0, 2), "qs": (2, 34)},
    "Q6_K": {"ql+qh": (0, 192), "scales": (192, 208), "d": (208, 210)},
    "Q4_K": {"d+dmin": (0, 4), "scales": (4, 16), "qs": (16, 144)},
    "Q5_K": {"d+dmin": (0, 4), "scales": (4, 16), "qh+qs": (16, 176)},
    "IQ4_XS": {"d": (0, 2), "scales_h+scales_l": (2, 8), "qs": (8, 136)},
    "TQ2_0": {"qs": (0, 64), "d": (64, 66)},
}
STEP_BLOCKS = 1 << 16  # blocks read at once


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 19])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    g = gguf_read.read(a.gguf)
    size = os.path.getsize(a.gguf)
    off = g["data_start"]
    qt = [t for t in sorted(g["tensors"], key=lambda t: t["abs_offset"]) if t["type_name"] in RANGES]
    raw_rest = size - off - sum(t["nbytes"] for t in qt)
    with open(a.gguf, "rb") as f:
        header = f.read(off)
    ver = subprocess.run(["zstd", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    res = {
        "file": os.path.basename(a.gguf),
        "original_bytes": size,
        "header_bytes": off,
        "raw_rest_bytes": raw_rest,
        "zstd_version": ver,
    }
    for lvl in a.levels:
        z = Zstd(lvl)
        z.write(header)
        hz = z.close()
        streams = {}
        for kind in sorted({t["type_name"] for t in qt}):
            bb = BLOCK_BYTES[kind]
            for name, (s0, s1) in RANGES[kind].items():
                z = Zstd(lvl)
                n_in = 0
                for t in qt:
                    if t["type_name"] != kind:
                        continue
                    nblk = t["nbytes"] // bb
                    for b0 in range(0, nblk, STEP_BLOCKS):
                        m = min(STEP_BLOCKS, nblk - b0)
                        raw = np.fromfile(a.gguf, np.uint8, count=m * bb, offset=t["abs_offset"] + b0 * bb)
                        part = np.ascontiguousarray(raw.reshape(m, bb)[:, s0:s1]).tobytes()
                        n_in += len(part)
                        z.write(part)
                streams[f"{kind}.{name}"] = {"in": n_in, "out": z.close()}
                print(f"-{lvl} Z3 {kind}.{name}: {n_in} -> {streams[f'{kind}.{name}']['out']}", flush=True)
        total = hz + raw_rest + sum(v["out"] + LENGTH_BYTES for v in streams.values())
        res[f"level{lvl}"] = {"header_out": hz, "Z3_streams": streams, "Z3_bytes": total, "Z3_fraction": total / size}
        print(f"-{lvl}: Z3 {total} = {100 * total / size:.4f}%", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as fj:
        json.dump(res, fj, indent=1)


if __name__ == "__main__":
    main()
