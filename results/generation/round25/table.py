"""PREDICTIONS X1-X6: median_token_ms of each process's last round per configuration, and the ratio to 12 bits, 24 blocks, threads 256 on the same file.

python3 table.py run_ab.log
"""

import re
import statistics as st
import sys

PAT = re.compile(
    r"(bf16|f16n|f16)_(b\d+)_g(\d+)_T(\d+)_r\d+: exit (\d+), tokens (\w+), .* 2:([0-9.]+)"
)


def main():
    rows, tokens, bad = {}, {}, 0
    with open(sys.argv[1]) as f:
        for line in f:
            m = PAT.match(line)
            if m:
                k = (m[1], m[2], int(m[3]), int(m[4]))
                rows.setdefault(k, []).append(float(m[7]))
                tokens.setdefault(m[1], set()).add(m[6])
                bad += m[5] != "0"
    print(f"nonzero exits: {bad}; tokens per file: {tokens}")
    for k in sorted(rows):
        s = sorted(rows[k])
        ref = st.median(rows[(k[0], "b12", 24, 256)])
        print(
            f"{k[0]} {k[1]} blocks {k[2]} T {k[3]}: n={len(s)} min {s[0]:.2f} median {st.median(s):.2f} max {s[-1]:.2f}; / 12 bits 24 blocks {st.median(s) / ref:.3f}"
        )


if __name__ == "__main__":
    main()
