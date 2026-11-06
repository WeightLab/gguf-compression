"""PREDICTIONS W1-W6 (second series): per configuration, median_token_ms of each process's last round, and the ratio to 12 bits at 24 blocks on the same file.

python3 table.py run_aa.log
"""

import re
import statistics as st
import sys

PAT = re.compile(r"(bf16|f16n)_(.+)_r(\d+): exit (\d+), tokens (\w+), .* 2:([0-9.]+)")


def main():
    rows = {}
    tokens = {}
    bad = 0
    with open(sys.argv[1]) as f:
        for line in f:
            m = PAT.match(line)
            if m:
                rows.setdefault((m[1], m[2]), []).append(float(m[6]))
                tokens.setdefault((m[1], m[2]), set()).add(m[5])
                bad += m[4] != "0"
    print(f"nonzero exits: {bad}")
    for (fam, name), v in rows.items():
        ref = st.median(rows[(fam, "b12_g24")])
        mmv = st.median(rows[(fam, "mmv")])
        s = sorted(v)
        print(
            f"{fam} {name}: n={len(v)} min {s[0]:.2f} median {st.median(s):.2f} max {s[-1]:.2f}; "
            f"/ 12 bits {st.median(s) / ref:.3f} (minima {s[0] / min(rows[(fam, 'b12_g24')]):.3f}); "
            f"/ mmv {st.median(s) / mmv:.3f}; tokens {','.join(sorted(tokens[(fam, name)]))}"
        )


if __name__ == "__main__":
    main()
