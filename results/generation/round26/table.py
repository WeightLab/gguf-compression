"""PREDICTIONS Z1-Z3: median_token_ms of each process's last round; ratio to `old` (12 bits, 24 blocks) on the same file and to `mmv`.

python3 table.py run_ac.log
"""

import re
import statistics as st
import sys

PAT = re.compile(
    r"(bf16|f16n|f16)_(\w+)_r\d+: exit (\d+), tokens (\w+), .* 2:([0-9.]+)"
)


def main():
    rows, tokens, bad = {}, {}, 0
    with open(sys.argv[1]) as f:
        for line in f:
            m = PAT.match(line)
            if m:
                rows.setdefault((m[1], m[2]), []).append(float(m[5]))
                tokens.setdefault(m[1], set()).add(m[4])
                bad += m[3] != "0"
    print(f"nonzero exits: {bad}; tokens per file: {tokens}")
    mmv = {
        f: st.median(rows[(f2, "mmv")])
        for f, f2 in (("bf16", "bf16"), ("f16", "bf16"), ("f16n", "f16n"))
    }
    for k in sorted(rows):
        s = sorted(rows[k])
        ref = st.median(rows[(k[0], "old")]) if (k[0], "old") in rows else float("nan")
        print(
            f"{k[0]} {k[1]}: n={len(s)} min {s[0]:.2f} median {st.median(s):.2f} max {s[-1]:.2f}; / old {st.median(s) / ref:.3f}; / mmv {st.median(s) / mmv[k[0]]:.3f}"
        )


if __name__ == "__main__":
    main()
