"""PREDICTIONS S15, per process: median_token_ms of the last round of generation, and mean graphics clock while the process ran.

    python3 s15_table.py run_z.log run_z2.log s15b_clock.csv s15b_times.txt

Ratio is padded / not padded, on the same statistic.
"""

import csv
import re
import statistics as st
import sys


def rounds(path, pat):
    out = {"pad0": [], "pad": []}
    with open(path) as f:
        for line in f:
            m = re.match(pat, line)
            if m:
                out[m[1]].append(float(m[2]))
    return out


def clocks(csv_path, times_path):
    """Graphics clock while the GPU was busy (above 50%), per process. nvidia-smi logs local time, one hour after the UTC of the script."""
    samples = []
    with open(csv_path) as f:
        for r in list(csv.reader(f))[1:]:
            if len(r) > 5:
                h, rest = r[0].split()[1][:2], r[0].split()[1][2:8]
                t = f"{int(h) - 1:02d}{rest}"
                samples.append((t, float(r[1].split()[0]), int(r[5].split()[0])))
    span = {}
    with open(times_path) as f:
        for line in f:
            t, what, label = line.split()
            span.setdefault(label, {})[what] = t
    out = {}
    for label, s in span.items():
        c = [
            x for t, x, u in samples if s["start"] <= t <= s.get("end", "99") and u > 50
        ]
        if c:
            out[label] = st.mean(c)
    return out


def show(name, d):
    a, b = sorted(d["pad0"]), sorted(d["pad"])
    print(
        f"{name}: not padded n={len(a)} min {a[0]:.3f} median {st.median(a):.3f} max {a[-1]:.3f}"
    )
    print(
        f"{name}: padded     n={len(b)} min {b[0]:.3f} median {st.median(b):.3f} max {b[-1]:.3f}"
    )
    print(
        f"{name}: padded / not padded: min {b[0] / a[0]:.3f}, median {st.median(b) / st.median(a):.3f}"
    )


def main():
    first = rounds(sys.argv[1], r"s15_(pad0|pad)_r\d+:.*median_token_ms ([0-9.]+)")
    show("first 5 pairs", first)
    second = rounds(sys.argv[2], r"s15b_(pad0|pad)_r\d+:.* 2:([0-9.]+)")
    show("second 15 pairs", second)
    print(
        "second, all values, not padded:", " ".join(f"{x:.2f}" for x in second["pad0"])
    )
    print(
        "second, all values, padded:    ", " ".join(f"{x:.2f}" for x in second["pad"])
    )
    c = clocks(sys.argv[3], sys.argv[4])
    for pair, (x, y) in enumerate(zip(second["pad0"], second["pad"], strict=True), 1):
        print(
            f"pair {pair}: not padded {x:.2f} ms at {c[f's15b_pad0_r{pair}']:.0f} MHz; padded {y:.2f} ms at {c[f's15b_pad_r{pair}']:.0f} MHz"
        )


if __name__ == "__main__":
    main()
