"""Tables of run_r.sh from the llama-batched-bench logs: median seconds over rounds, and the ratio to the table's build.

python3 table.py [directory of logs]
"""

import re
import statistics
import sys
from pathlib import Path

ROW = re.compile(
    r"^\|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|"
)
FILES = ["l1_q8", "q15_q8", "q15_q6", "q15_q4km"]
MMQ = ["base", "t128", "t512", "i128", "t512i128", "occ1", "occ4", "sk", "cublas"]
MMVQ = ["base", "nwc1", "nwc2", "nwc4", "mmq"]


def rows(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = ROW.match(line)
        if m:
            pp, _, pl = int(m[1]), int(m[2]), int(m[3])
            out[(pp, pl)] = (float(m[5]), float(m[7]))
    return out


def med(d, kind, f, v, key, col):
    vals = []
    for p in sorted(d.glob(f"{kind}_{f}_{v}_r*.out")):
        r = rows(p)
        if key in r:
            vals.append(r[key][col])
    return (statistics.median(vals), len(vals)) if vals else (None, 0)


def table(d, title, kind, variants, keys, col):
    print(f"\n{title}")
    print("file      " + "".join(f"{v:>10}" for v in variants) + "   rounds")
    for key in keys:
        print(f"-- {key}")
        for f in FILES:
            b, _ = med(d, kind, f, "base", key, col)
            cells = []
            ns = set()
            for v in variants:
                m, n = med(d, kind, f, v, key, col)
                ns.add(n)
                if m is None:
                    cells.append("         -")
                elif v == "base":
                    cells.append(f"{m:9.3f}s")
                else:
                    cells.append(f"{m / b:10.3f}")
            print(f"{f:10}" + "".join(cells) + f"   {sorted(ns)}")


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    print(
        "Base in seconds, others as time / base. Median over rounds, processes in turn."
    )
    table(
        d, "Prompts: T_PP at 1 sequence (npp, npl)", "pp", MMQ, [(128, 1), (512, 1)], 0
    )
    table(
        d,
        "Generation at 16, 32 sequences: T_TG (npp, npl)",
        "gq",
        MMQ,
        [(32, 16), (32, 32)],
        1,
    )
    table(
        d,
        "Generation at 2-8 sequences: T_TG (npp, npl); mmq = LLAMA_MMVQ_MAX=1",
        "gv",
        MMVQ,
        [(32, n) for n in (2, 3, 4, 6, 8)],
        1,
    )


if __name__ == "__main__":
    main()
