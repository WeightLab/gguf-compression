"""Tables of RESULTS sections 23 (rounds 2-4) and 27 (round 5), from results/gpu_v4/bench{2,3,4,5}.json (gpu_v5_bench.py): per q stream,
each kernel's median time over the rounds as a fraction of decode3's (and of diag_notile's for round 3), decode3's
G symbols/s, the fastest kernel's; every row's equality with decode3, clock and free memory. Writes
results/gpu_v4/table_rounds2-4.{txt,json} and table_round5.{txt,json}."""

import collections
import json
import statistics as st

D = "results/gpu_v4"


def summarize(path):
    with open(path) as f:
        B = json.load(f)
    rows = B["rows"]
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        g[(r["file"].split("/")[-1], r["symbols"], r["B"])][r["kernel"]].append(r["s"])
    out = []
    for (f, n, b), v in g.items():
        m = {k: st.median(t) for k, t in v.items()}
        rec = {
            "file": f,
            "symbols": n,
            "B": b,
            "decode3_gsym_s": n / m["decode3"] / 1e9,
            "over_decode3": {k: x / m["decode3"] for k, x in m.items()},
        }
        if "diag_notile" in m:
            rec["over_notile"] = {k: x / m["diag_notile"] for k, x in m.items() if k.startswith("diag")}
        out.append(rec)
    meta = {
        "rows": len(rows),
        "full_clock_rows": sum(r["mhz"] >= 1650 for r in rows),
        "decode_kernels_equal": all(r["equal_to_decode3"] for r in rows if not r["kernel"].startswith("diag")),
        "min_free_gib": min(r["free_bytes"] for r in rows) / 2**30,
        "attrs": B["meta"]["attrs"],
    }
    return meta, out


def table(tags, name):
    L, J = [], {}
    for tag in tags:
        meta, out = summarize(f"{D}/{tag}.json")
        J[tag] = {"meta": meta, "streams": out}
        L += [f"{tag}: {meta}"]
        for r in out:
            cells = "  ".join(f"{k} {x:.3f}" for k, x in r["over_decode3"].items() if k != "decode3")
            L.append(
                f"  {r['file']} {r['symbols']:,} B {r['B']}: decode3 {r['decode3_gsym_s']:.2f} G sym/s; / decode3: {cells}"
            )
            if "over_notile" in r:
                L.append("    / diag_notile: " + "  ".join(f"{k} {x:.3f}" for k, x in r["over_notile"].items()))
        L.append("")
    text = "\n".join(L)
    print(text)
    with open(f"{D}/{name}.txt", "w") as f:
        f.write(text + "\n")
    with open(f"{D}/{name}.json", "w") as f:
        json.dump(J, f, indent=1)


def main():
    table(("bench2", "bench3", "bench4"), "table_rounds2-4")
    table(("bench5",), "table_round5")


if __name__ == "__main__":
    main()
