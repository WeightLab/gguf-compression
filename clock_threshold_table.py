"""Tables of RESULTS section 20 from results/clock_threshold/: the driver's clock after host waits
(clock_threshold.py, trials.json) and the IQ4_XS runs (clock_probe.py, r*_*.json), with nvidia-smi per step."""

import glob
import json
import statistics as st

from clock_table import load, monitor

D = "results/clock_threshold"
CONDS = ["1B_plain", "8B_plain", "1B_keep", "8B_keep"]


def thresholds(trials):
    """Per gap: medians over rounds of the clock before the wait, the first probe after it, and their ratio; the
    lowest probe of the ramp; the time of the first probe after the wait; the first ramp time at 0.95 of before."""
    out = {}
    for g in sorted({t["gap_ms"] for t in trials}):
        ts = [t for t in trials if t["gap_ms"] == g]
        back = []
        for t in ts:
            ok = [ms for ms, m in t["ramp_ms_mhz"] if m >= 0.95 * t["before_mhz"]]
            back.append(ok[0] if ok else None)
        out[g] = {
            "rounds": len(ts),
            "slept_ms": st.median(t["slept_ms"] for t in ts),
            "before_mhz": st.median(t["before_mhz"] for t in ts),
            "first_mhz": st.median(t["ramp_ms_mhz"][0][1] for t in ts),
            "first_over_before": st.median(t["ramp_ms_mhz"][0][1] / t["before_mhz"] for t in ts),
            "ramp_min_mhz": min(min(m for _, m in t["ramp_ms_mhz"]) for t in ts),
            "first_probe_ms": st.median(t["ramp_ms_mhz"][0][0] for t in ts),
            "back_095_ms": back,
        }
    return out


def run_stats(d):
    dec = [x["mhz"] for x in d["launches"] if x["kernel"] == "decode3" and x["mhz"]]
    return {"gbs": d["bytes"] / d["kernel_s"] / 1e9, "wall_s": d["wall_s"], "mhz_med": st.median(dec)}


def main():
    with open(f"{D}/trials.json") as f:
        T = json.load(f)
    th = thresholds(T["trials"])
    L = [f"clock_threshold.py: {T['meta']}", ""]
    L.append("gap ms  slept ms  before MHz  first MHz  first/before  ramp min MHz  first probe ms  back to 0.95 (ms)")
    for g, r in th.items():
        L.append(
            f"{g:6d}  {r['slept_ms']:8.2f}  {r['before_mhz']:10.1f}  {r['first_mhz']:9.1f}  {r['first_over_before']:12.4f}"
            f"  {r['ramp_min_mhz']:12.1f}  {r['first_probe_ms']:14.3f}  {r['back_095_ms']}"
        )
    L += ["", "IQ4_XS, B = 256 (clock_probe.py): GB/s of GGUF bytes per kernel second; decode3 probed clock, median"]
    med = {}
    for c in CONDS:
        s = [run_stats(load(p)) for p in sorted(glob.glob(f"{D}/r*_{c}.json"))]
        med[c] = {k: st.median(x[k] for x in s) for k in s[0]}
        each = ", ".join(f"{x['gbs']:.3f} at {x['mhz_med']:.1f} MHz" for x in s)
        L.append(f"{c:9s} runs {len(s)}  GB/s {med[c]['gbs']:.3f}  MHz {med[c]['mhz_med']:.1f}  ({each})")
    for a, b in (("8B_plain", "1B_plain"), ("8B_keep", "1B_keep"), ("1B_keep", "1B_plain"), ("8B_keep", "8B_plain")):
        L.append(
            f"{a} / {b}: GB/s {med[a]['gbs'] / med[b]['gbs']:.3f}, MHz {med[a]['mhz_med'] / med[b]['mhz_med']:.3f}"
        )
    L += ["", "nvidia-smi, 4 Hz (throttle reasons, last byte: 00 none, 01 GPU idle):"]
    L += monitor(f"{D}/run_clock2.log", f"{D}/gpu_monitor_clock2.csv")
    text = "\n".join(L)
    print(text)
    with open(f"{D}/table.txt", "w") as f:
        f.write(text + "\n")
    with open(f"{D}/table.json", "w") as f:
        json.dump({"thresholds": th, "iq4_xs": med}, f, indent=1)


if __name__ == "__main__":
    main()
