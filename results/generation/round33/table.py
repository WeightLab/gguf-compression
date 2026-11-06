"""PREDICTIONS AJ1: Q5_K in the list of one warp (q5on) against out of it (q5off). Time ratio q5on / q5off on medians.

python3 table.py    (from results/generation/round33)
"""

import glob
import re
import statistics as st


def main():
    gen = {}
    tokens = {}
    with open("run_aj.log") as f:
        for line in f:
            m = re.match(
                r"g_(Q5_K_\w)_(q5on|q5off)_r\d+: exit (\d+), tokens (\w+), .* 2:([0-9.]+)",
                line,
            )
            if m:
                gen.setdefault((m[1], m[2]), []).append(float(m[5]))
                tokens.setdefault(m[1], set()).add(m[4])
    for t in sorted(tokens):
        a, b = st.median(gen[(t, "q5on")]), st.median(gen[(t, "q5off")])
        print(
            f"{t} one column: on {a:.2f} off {b:.2f} ms, on/off {a / b:.3f}; tokens {sorted(tokens[t])}"
        )
    cols = {}
    for f in glob.glob("c_*.out"):
        m = re.match(r"c_(Q5_K_\w)_(q5on|q5off)_r\d+\.out", f)
        with open(f) as h:
            for line in h:
                c = [x.strip() for x in line.split("|")]
                if len(c) > 8 and c[3].isdigit():
                    cols.setdefault((m[1], m[2], int(c[3])), []).append(float(c[7]))
    for k in sorted(cols):
        if k[1] == "q5on":
            a, b = st.median(cols[k]), st.median(cols[(k[0], "q5off", k[2])])
            print(
                f"{k[0]} columns {k[2]}: generation s on {a:.3f} off {b:.3f}, on/off {a / b:.3f}"
            )


if __name__ == "__main__":
    main()
