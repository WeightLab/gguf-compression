"""Tables of RESULTS section 23 from results/gpu_v4/bench.json (gpu_v4_bench.py): per stream, the median time of
decode3 and of each v4 candidate over the rounds, their ratios, G symbols/s and symbols per SM cycle at the probed
clock, equality with decode3; and the occupancy sweep. Writes results/gpu_v4/table.{txt,json}."""

import collections
import json
import statistics as st

D = "results/gpu_v4"


def main():
    with open(f"{D}/bench.json") as f:
        B = json.load(f)
    sms = B["meta"]["sms"]
    groups = collections.defaultdict(list)
    for r in B["rows"]:
        groups[(r["file"].split("/")[-1], r["stream"])].append(r)
    L = [f"bench: {B['meta']}", ""]
    L.append(
        "file | stream symbols | B | kernel | median s | / decode3 | G sym/s | sym per SM cycle | probe MHz | equal"
    )
    out = []
    for (f, si), rs in groups.items():
        med = {}
        for k in sorted({r["kernel"] for r in rs}):
            kr = [r for r in rs if r["kernel"] == k]
            med[k] = {
                "s": st.median(r["s"] for r in kr),
                "mhz": st.median(r["mhz"] for r in kr),
                "equal": all(r["equal_to_decode3"] in (None, True) for r in kr),
                "n": kr[0]["symbols"],
                "B": kr[0]["B"],
            }
        for k, m in med.items():
            g = m["n"] / m["s"] / 1e9
            row = {
                "file": f,
                "stream": si,
                "kernel": k,
                **m,
                "over_decode3": m["s"] / med["decode3"]["s"],
                "gsym_s": g,
                "sym_per_sm_cycle": m["n"] / (m["s"] * m["mhz"] * 1e6 * sms),
            }
            out.append(row)
            L.append(
                f"{f} | {m['n']:,} | {m['B']} | {k} | {m['s']:.5f} | {row['over_decode3']:.3f} | {g:.2f} | "
                f"{row['sym_per_sm_cycle']:.3f} | {m['mhz']:.0f} | {m['equal']}"
            )
    # summary over streams of at least 16 M symbols
    L += ["", "medians over streams of at least 16 M symbols (B = 256 and 64 separately): time / decode3"]
    summ = {}
    for b in (256, 64):
        for k in sorted({r["kernel"] for r in out}):
            v = [r["over_decode3"] for r in out if r["kernel"] == k and r["B"] == b and r["n"] >= 16_000_000]
            if v:
                summ[f"{k}_B{b}"] = {"median": st.median(v), "min": min(v), "max": max(v), "streams": len(v)}
                L.append(
                    f"  B {b} {k:10s}: median {st.median(v):.3f} (range {min(v):.3f}-{max(v):.3f}, {len(v)} streams)"
                )
    L += ["", "occupancy sweep: resident work-groups per SM (driver), median time over rounds, / time at extra 0"]
    sw = collections.defaultdict(list)
    for r in B["sweep"]:
        sw[(r["file"].split("/")[-1], r["kernel"])].append(r)
    sweep = []
    for (f, k), rs in sw.items():
        base = st.median(r["s"] for r in rs if r["extra_shared"] == 0)
        for X in sorted({r["extra_shared"] for r in rs}):
            xr = [r for r in rs if r["extra_shared"] == X]
            t = st.median(r["s"] for r in xr)
            sweep.append(
                {
                    "file": f,
                    "kernel": k,
                    "extra": X,
                    "resident": xr[0]["resident_wg_per_sm"],
                    "s": t,
                    "over_base": t / base,
                    "mhz": st.median(r["mhz"] for r in xr),
                }
            )
            L.append(f"  {f} {k} extra {X:6d} B: resident {xr[0]['resident_wg_per_sm']}, {t:.5f} s, x{t / base:.3f}")
    text = "\n".join(L)
    print(text)
    with open(f"{D}/table.txt", "w") as fo:
        fo.write(text + "\n")
    with open(f"{D}/table.json", "w") as fo:
        json.dump({"streams": out, "summary": summ, "sweep": sweep}, fo, indent=1)


if __name__ == "__main__":
    main()
