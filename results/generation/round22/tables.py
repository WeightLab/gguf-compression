"""Tables of RESULTS.md section 38, from round12, round16, round20, round21 and round22.

python3 tables.py [path of results/generation]
"""

import collections
import csv
import gzip
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

G = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent
ROW = re.compile(
    r"^\|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|"
)


def rows(p):
    o = {}
    with open(p) as f:
        for line in f:
            m = ROW.match(line)
            if m:
                o[(int(m[1]), int(m[3]))] = (float(m[5]), float(m[7]))
    return o


def med(d, pat, key, col):
    return st.median(rows(p)[key][col] for p in (G / d).glob(pat))


def text_lines(p):
    if str(p).endswith(".gz"):
        with gzip.open(p, "rt", errors="replace") as f:
            return f.readlines()
    with open(p) as f:
        return f.readlines()


def tsv(p):
    with open(p) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def bench(pat, rx):
    out = collections.defaultdict(list)
    for p in (G / "round21").glob(pat):
        for line in text_lines(p):
            m = re.search(rx, line)
            if m:
                out[m.groups()[:-1]].append(float(m.groups()[-1]))
    return out


print(
    "S1. Blocks at once against registers read from the ELF; budget 65,536 thread-registers per SM, 6 SMs"
)
reg = {}
for r in tsv(G / "round21/static_reg.tsv"):
    m = re.search(r"probeILi(\d+)ELi(\d+)E", r["args"])
    if m:
        reg[(m[2], m[1])] = int(r["regs"])
b6 = bench("bench6_r*.err*", r"BENCH6 T=(\d+) N=(\d+) launched=\d+ max_blocks=([\d.]+)")
print(
    "T values registers measured_blocks floor(65536/(T*registers))*6 thread_registers_per_SM"
)
for k in sorted(b6, key=lambda k: (int(k[0]), int(k[1]))):
    T, r = int(k[0]), reg[k]
    mb = st.median(b6[k])
    print(T, k[1], r, f"{mb:.0f}", 6 * (65536 // (T * r)), f"{mb * T / 6 * r:.0f}")

print(
    "\nS2. Time per operation against the code of the loop (ns per fused multiply-add in one warp, best of 5, median of 2 processes)"
)
ic = {}
for r in tsv(G / "round21/static_icache.tsv"):
    m = re.search(r"probeILi(\d+)E", r["args"])
    if m:
        ic[m[1]] = int(r["text_bytes"])
b7 = bench(
    "bench7_r*.err*", r"BENCH7 N=(\d+) blocks=(\d+) best_ms=[\d.]+ ns_per_op=([\d.]+)"
)
print(
    "code_KiB N blocks_1 blocks_6 blocks_192 (N above 2560 is not fully unrolled by the compiler)"
)
for n in sorted({k[0] for k in b7}, key=lambda n: (ic[n], int(n))):
    print(
        f"{ic[n] / 1024:.1f}",
        n,
        *(f"{st.median(b7[(n, b)]):.3f}" for b in ("1", "6", "192")),
    )

print(
    "\nStack accesses, code, time at prompts of 512 / table (round21 for the last row of each file; others round16)"
)
for f, t in (("l1_q8", "8"), ("q15_q6", "14"), ("q15_q4km", "12")):
    for v, d in (("i128", "round16"), ("t128i128", "round16"), ("i128occ1", "round16")):
        fr = [
            r
            for r in tsv(
                G / f"round20/frames_{v}.tsv"
                if v != "i128occ1"
                else G / "round21/frames_i128occ1.tsv"
            )
            if r["kernel"] == "mul_mat_q"
            and r["type"] == t
            and r["args"].startswith("Li64")
        ][0]
        c = [
            r
            for r in tsv(
                G / f"round20/static_{v}.tsv"
                if v != "i128occ1"
                else G / "round21/static_i128occ1.tsv"
            )
            if r["kernel"] == "mul_mat_q"
            and r["type"] == t
            and r["args"].startswith("Li64ELb0")
        ][0]
        print(
            f,
            v,
            "stack",
            int(fr["STL"]) + int(fr["LDL"]),
            "KiB",
            int(c["text_bytes"]) // 1024,
            f"{med(d, f'pp_{f}_{v}_r*.out', (512, 1), 0) / med(d, f'pp_{f}_base_r*.out', (512, 1), 0):.3f}",
        )
    fr = [
        r
        for r in tsv(G / "round21/frames_t512i128occ1.tsv")
        if r["kernel"] == "mul_mat_q"
        and r["type"] == t
        and r["args"].startswith("Li64")
    ][0]
    c = [
        r
        for r in tsv(G / "round21/static_t512i128occ1.tsv")
        if r["kernel"] == "mul_mat_q"
        and r["type"] == t
        and r["args"].startswith("Li64ELb0")
    ][0]
    print(
        f,
        "t512i128occ1 stack",
        int(fr["STL"]) + int(fr["LDL"]),
        "registers",
        c["regs"],
        "KiB",
        int(c["text_bytes"]) // 1024,
        f"{med('round21', f'pp_{f}_t512i128occ1_r*.out', (512, 1), 0) / med('round21', f'pp_{f}_tbl_r*.out', (512, 1), 0):.3f}",
    )
    fr = [
        r
        for r in tsv(G / "round20/frames_t512i128.tsv")
        if r["kernel"] == "mul_mat_q"
        and r["type"] == t
        and r["args"].startswith("Li64")
    ][0]
    print(
        f,
        "t512i128 stack",
        int(fr["STL"]) + int(fr["LDL"]),
        "(time in round15/table.txt)",
    )

print("\nS4. Warps x instructions / (I / 64), against the table's: model and measured")
inst = {
    v: {
        (r["type"], int(r["args"].split("E")[0][2:])): int(r["instructions"])
        for r in tsv(G / f"round20/frames_{v}.tsv")
        if r["kernel"] == "mul_mat_q"
    }
    for v in ("tbl", "t128")
}
print("threads 128, generation: type file J model measured")
for t, f in (("8", "l1_q8"), ("8", "q15_q8"), ("14", "q15_q6"), ("12", "q15_q4km")):
    for j in (16, 24, 32):
        print(
            t,
            f,
            j,
            f"{4 * inst['t128'][(t, j)] / (8 * inst['tbl'][(t, j)]):.3f}",
            f"{med('round16', f'gq_{f}_t128_r*.out', (32, j), 1) / med('round16', f'gq_{f}_base_r*.out', (32, j), 1):.3f}",
        )
print(
    "threads 64 (registers 158-220, none eligible): model in round21/model_s4.txt; measured, file, then 8, 16, 32 columns"
)
for f in ("l1_q8", "q15_q6", "q15_q4km"):
    print(
        f,
        *(
            f"{med('round21', f'gq_{f}_t64_r*.out', (32, n), 1) / med('round21', f'gq_{f}_tbl_r*.out', (32, n), 1):.3f}"
            for n in (8, 16, 32)
        ),
    )

print(
    "\nS10. Threads 128 at occupancy 4: time / table's, file, columns; threads 128, threads 128 occupancy 4, default"
)
for n in (16, 32, 48, 64):
    for f in ("l1_q8", "q15_q8", "q15_q6", "q15_q4km"):
        b = med("round22", f"gq_{f}_tbl_r*.out", (32, n), 1)
        print(
            n,
            f,
            *(
                f"{med('round22', f'gq_{f}_{v}_r*.out', (32, n), 1) / b:.3f}"
                for v in ("t128", "t128occ4", "q8")
            ),
        )

print(
    "\nS6. Pass 1, relative L2 against the same file unperturbed: tensor, then control, 1e-7, 1e-5, 1e-3; in round21/layers_*.txt"
)
for f in ("l1_q8", "q15_q6", "q15_q4km", "bf16"):
    L = [x.split() for x in text_lines(G / f"round21/layers_{f}.txt")][1:]
    p = [x for x in L if x[0] == "1"]
    for x in (p[0], p[1], p[-3], p[-1]):
        print(f, *x[1:])

print(
    "\nS12. GPU against the CPU with the GPU hidden, relative L2; file, pass, first layer, last layer, output"
)
for f in ("q15_q6", "q15_q4km", "q15_q8", "l1_q4km", "l1_q8"):
    L = [x.split() for x in text_lines(G / f"round22/layers_{f}.txt")][1:]
    for q in ("1", "2"):
        p = [x for x in L if x[0] == q]
        print(f, q, p[0][3], p[-3][3], p[-1][3], "control", p[-1][2])

print("\nmmvq at one column, ms per token against warps, round12/run_q.log")
d = collections.defaultdict(list)
for line in text_lines(G / "round12/run_q.log"):
    m = re.match(r"(\w+?)_(nw\d+)_r\d+: exit 0.*median_token_ms ([\d.]+)", line)
    if m:
        d[(m[1], m[2])].append(float(m[3]))
for f in sorted({k[0] for k in d}):
    y = np.array([st.median(d[(f, f"nw{w}")]) for w in (1, 2, 4, 8)])
    print(
        f"{f:9}",
        *(f"{v:.2f}" for v in y),
        f"per warp, 1-4: {(y[2] - y[0]) / 3:.2f} ms; 4-8: {(y[3] - y[2]) / 4:.2f} ms",
    )
