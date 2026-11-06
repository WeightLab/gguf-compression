"""The Pascal default against the table, as it stands after run_w.sh: time / table's time.
Q4_K_M files at 4-32 columns from round19 (lib q8, the default); all other cells from round17 (lib def), where q8 runs the same kernels: q8 differs only on Q4_K at J 8.

python3 table.py   (run from results/generation/round19 or give the path of results/generation)
"""

import re
import statistics
import sys
from pathlib import Path

ROW = re.compile(
    r"^\|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|"
)
ALL = [
    "l1_q8",
    "q15_q8",
    "g2_q8",
    "q15_q6",
    "q15_iq4",
    "l1_q4km",
    "q15_q4km",
    "g2_q4km",
]


def rows(path):
    out = {}
    for line in path.read_text().splitlines():
        m = ROW.match(line)
        if m:
            out[(int(m[1]), int(m[3]))] = (float(m[5]), float(m[7]))
    return out


def med(d, pat, key, col):
    vals = [r[key][col] for r in (rows(p) for p in sorted(d.glob(pat))) if key in r]
    return (
        statistics.median(vals),
        len(vals),
        (max(vals) - min(vals)) / statistics.median(vals),
    )


def cell(root, f, kind, key, col):
    n = key[1]
    if f.endswith("q4km") and kind != "pp" and n in (4, 5, 6, 7, 8, 16, 32):
        d, k, v = root / "round19", "gq", "q8"
    else:
        d, k, v = root / "round17", kind, "def"
    a = med(d, f"{k}_{f}_tbl_r*.out", key, col)
    b = med(d, f"{k}_{f}_{v}_r*.out", key, col)
    return b[0] / a[0], a[0], max(a[2], b[2]), min(a[1], b[1])


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent
    print(
        "Default / table, median over 3 rounds, processes in turn. Generation T_TG at -npp 32, -ntg 64; prompts T_PP at 1 sequence."
    )
    print(
        "row      "
        + "".join(f"{f:>10}" for f in ALL)
        + "   largest spread of rounds; table's seconds of the first file"
    )
    specs = [("gv", (32, n), 1, f"{n} cols") for n in range(1, 9)]
    specs += [("gq", (32, n), 1, f"{n} cols") for n in (16, 24, 32, 40, 48, 64)]
    specs += [("pp", (128, 1), 0, "pp 128"), ("pp", (512, 1), 0, "pp 512")]
    for kind, key, col, name in specs:
        cells = [cell(root, f, kind, key, col) for f in ALL]
        print(
            f"{name:9}"
            + "".join(f"{c[0]:10.3f}" for c in cells)
            + f"   {max(c[2] for c in cells):.3f}; {cells[0][1]:.3f} s; rounds {sorted({c[3] for c in cells})}"
        )
    print(
        "\nq8 / def on Q4_K_M, round19 (cost of the quantized sum at J 8); qs / def, round18 (at all widths), same files"
    )
    for n in (4, 5, 6, 7, 8, 16, 32):
        key = (32, n)
        print(
            f"{n:3} cols "
            + " ".join(
                f"{med(root / 'round19', f'gq_{f}_q8_r*.out', key, 1)[0] / med(root / 'round19', f'gq_{f}_def_r*.out', key, 1)[0]:.3f}"
                for f in ALL[-3:]
            )
        )
    for key, col, k, name in (
        ((32, 4), 1, "gq", "qs 4"),
        ((32, 8), 1, "gq", "qs 8"),
        ((32, 16), 1, "gq", "qs 16"),
        ((32, 32), 1, "gq", "qs 32"),
        ((128, 1), 0, "pp", "qs pp 128"),
        ((512, 1), 0, "pp", "qs pp 512"),
    ):
        print(
            f"{name:9}"
            + " ".join(
                f"{med(root / 'round18', f'{k}_{f}_qs_r*.out', key, col)[0] / med(root / 'round18', f'{k}_{f}_def_r*.out', key, col)[0]:.3f}"
                for f in ALL[-3:]
            )
        )


if __name__ == "__main__":
    main()
