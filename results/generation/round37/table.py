"""PREDICTIONS AN1-AN2: median_token_ms of each process's last round; ratio to `old` (12 bits, 24 blocks) and to the file's plain `.gguf`.

python3 table.py run_an.log
"""

import re
import statistics as st
import sys

PAT = re.compile(
    r"(bf16|f16n|f16)_(old|an|gguf)_r\d+: exit (\d+), tokens (\w+), .* 2:([0-9.]+)"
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
    for k in sorted(rows):
        s = sorted(rows[k])
        print(
            f"{k[0]} {k[1]}: n={len(s)} min {s[0]:.2f} median {st.median(s):.2f} max {s[-1]:.2f}; "
            f"/ old {st.median(s) / st.median(rows[(k[0], 'old')]):.3f}; / gguf {st.median(s) / st.median(rows[(k[0], 'gguf')]):.3f}"
        )


if __name__ == "__main__":
    main()
