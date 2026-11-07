"""PREDICTIONS AM1-AM5. Median_token_ms of each process's last round per file and variant, and the ratio to am0; then prompt time by size per file, and the ratio F16 / F32.

python3 table.py    (from results/generation/round36)
"""

import glob
import re
import statistics as st


def main():
    rows, tokens, bad = {}, {}, 0
    with open("run_am.log") as f:
        for line in f:
            m = re.match(
                r"(bf16|f16n|f16|idx8)_(\w+)_r\d+: exit (\d+), tokens (\w+), .* 2:([0-9.]+)",
                line,
            )
            if m:
                rows.setdefault((m[1], m[2]), []).append(float(m[5]))
                tokens.setdefault((m[1], m[2]), set()).add(m[4])
                bad += m[3] != "0"
    print(f"nonzero exits: {bad}")
    for k in sorted(rows):
        s = sorted(rows[k])
        base = st.median(rows[(k[0], "am0")])
        print(
            f"{k[0]} {k[1]}: n={len(s)} min {s[0]:.2f} median {st.median(s):.2f} max {s[-1]:.2f}; / am0 {st.median(s) / base:.3f}; tokens {sorted(tokens[k])}"
        )
    pp = {}
    for f in glob.glob("pp_*.out"):
        m = re.match(r"pp_(model-\w+)_r\d+\.out", f)
        with open(f) as h:
            for line in h:
                c = [x.strip() for x in line.split("|")]
                if len(c) > 8 and c[1].isdigit():
                    pp.setdefault((m[1], int(c[1])), []).append(float(c[5]))
    sizes = sorted({k[1] for k in pp})
    print(
        "tokens: ms per prompt token, F16, F32, BF16 (median of processes); F16/F32; BF16/F32"
    )
    for n in sizes:
        a, b, c = (
            st.median(pp[(x, n)]) / n * 1000
            for x in ("model-f16", "model-f32", "model-bf16")
        )
        print(f"{n}: {a:.3f} {b:.3f} {c:.3f}; {a / b:.3f}; {c / b:.3f}")


if __name__ == "__main__":
    main()
