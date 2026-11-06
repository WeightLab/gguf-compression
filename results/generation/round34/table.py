"""PREDICTIONS AK1-AK2: Q5_K handover (h3) and threads 128 (h3t128) against the list as it was (q5on), generation time ratio on medians.

python3 table.py    (from results/generation/round34)
"""

import glob
import re
import statistics as st


def main():
    cols = {}
    for f in glob.glob("c_*.out"):
        m = re.match(r"c_(Q5_K_\w)_(\w+)_r\d+\.out", f)
        with open(f) as h:
            for line in h:
                c = [x.strip() for x in line.split("|")]
                if len(c) > 8 and c[3].isdigit():
                    cols.setdefault((m[1], int(c[3]), m[2]), []).append(float(c[7]))
    for k in sorted(cols):
        b = st.median(cols[(k[0], k[1], "q5on")])
        print(
            f"{k[0]} columns {k[1]} {k[2]}: n={len(cols[k])} s {st.median(cols[k]):.3f}; / q5on {st.median(cols[k]) / b:.3f}"
        )


if __name__ == "__main__":
    main()
