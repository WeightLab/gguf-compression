"""Tables of run_s.sh from the llama-batched-bench logs: median seconds over rounds and the ratio to the table's build; then where mmvq should hand over.

python3 table.py [directory of logs]
"""

import re
import statistics
import sys
from pathlib import Path

ROW = re.compile(
    r"^\|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|"
)
FOUR = ["l1_q8", "q15_q8", "q15_q6", "q15_q4km"]
ALL = [
    "l1_q8",
    "l1_q4km",
    "q15_q8",
    "q15_q6",
    "q15_q4km",
    "q15_iq4",
    "g2_q8",
    "g2_q4km",
]
MMQ = ["base", "t128", "i128", "t128i128", "t128occ1", "i128occ1"]
COLS = ["table", "nwc1", "mmq", "mmqt128"]


def rows(path):
    out = {}
    for line in path.read_text().splitlines():
        m = ROW.match(line)
        if m:
            out[(int(m[1]), int(m[3]))] = (float(m[5]), float(m[7]))
    return out


def med(d, kind, f, v, key, col):
    vals = [
        r[key][col]
        for r in (rows(p) for p in sorted(d.glob(f"{kind}_{f}_{v}_r*.out")))
        if key in r
    ]
    return (
        statistics.median(vals),
        len(vals),
        (max(vals) - min(vals)) / statistics.median(vals),
    )


def table(d, title, kind, files, variants, keys, col):
    print(f"\n{title}")
    print(
        "file      "
        + "".join(f"{v:>10}" for v in variants)
        + "   rounds, largest spread of rounds"
    )
    for key in keys:
        print(f"-- {key}")
        for f in files:
            b = med(d, kind, f, variants[0], key, col)[0]
            cells, ns, sp = [], set(), 0.0
            for v in variants:
                m, n, s = med(d, kind, f, v, key, col)
                ns.add(n)
                sp = max(sp, s)
                cells.append(f"{m:9.3f}s" if v == variants[0] else f"{m / b:10.3f}")
            print(f"{f:10}" + "".join(cells) + f"   {sorted(ns)} {sp:.3f}")


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    print(
        "First column in seconds, others as time / first. Median over 3 rounds, processes in turn."
    )
    table(d, "Prompts: T_PP (npp, npl)", "pp", FOUR, MMQ, [(128, 1), (512, 1)], 0)
    table(
        d,
        "Generation: T_TG (npp, npl)",
        "gq",
        FOUR,
        MMQ,
        [(32, n) for n in (16, 24, 32, 48, 64)],
        1,
    )
    table(
        d,
        "Generation at 2-8 sequences: T_TG; mmq and mmqt128 with LLAMA_MMVQ_MAX=1",
        "gv",
        ALL,
        COLS,
        [(32, n) for n in range(2, 9)],
        1,
    )
    print(
        "\nFirst width at which the faster mmq beats 1 warp mmvq, and whether threads 128 beats the table's mmq"
    )
    t128 = total = 0
    for f in ALL:
        first = None
        for n in range(2, 9):
            key = (32, n)
            v = med(d, "gv", f, "nwc1", key, 1)[0]
            a = med(d, "gv", f, "mmq", key, 1)[0]
            b = med(d, "gv", f, "mmqt128", key, 1)[0]
            total += 1
            t128 += b < a
            if first is None and min(a, b) < v:
                first = n
        print(f"{f:10} {first}")
    print(f"threads 128 faster than the table's mmq in {t128} of {total} cells")


if __name__ == "__main__":
    main()
