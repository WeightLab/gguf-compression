"""Relative L2 of each layer's output against a reference, from LLAMA_GQZ_LAYERS files.

python3 layers_compare.py reference other ...
"""

import sys

import numpy as np


def load(path):
    out = {}
    with open(path, "rb") as f:
        while True:
            name = f.read(32)
            if len(name) < 32:
                return out
            p, n = np.frombuffer(f.read(16), dtype="<u8")
            out[(int(p), name.rstrip(b"\0").decode())] = np.frombuffer(
                f.read(int(n) * 4), dtype="<f4"
            ).astype(np.float64)


def order(key):
    p, name = key
    return (p, int(name[6:]) if name.startswith("l_out-") else 10_000, name)


def main():
    ref = load(sys.argv[1])
    others = [load(p) for p in sys.argv[2:]]
    print("pass tensor " + " ".join(p.split("/")[-1] for p in sys.argv[2:]))
    for key in sorted(ref, key=order):
        cells = []
        for o in others:
            cells.append(
                f"{np.linalg.norm(o[key] - ref[key]) / np.linalg.norm(ref[key]):.3e}"
                if key in o and o[key].size == ref[key].size
                else "-"
            )
        print(key[0], key[1], *cells)


if __name__ == "__main__":
    main()
