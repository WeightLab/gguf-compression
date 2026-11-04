"""Tables of RESULTS section 22 from results/clock_idle/: the clock after long waits and under low duty cycles
(clock_idle.py, trials.json), and the 8B / 1B runs (clock_probe.py, r*_*.json): rates per GGUF byte and per weight,
probed clock, and the delay the keep-alive adds to short launches. Writes table.{txt,json}."""

import collections
import glob
import json
import statistics as st

import numpy as np

from clock_table import load, monitor

D = "results/clock_idle"
MODELS = ("1B_IQ4_XS", "8B_IQ4_XS", "1B_Q8_0", "8B_Q8_0")
FULL_MHZ = 1650  # a run "at full clock": its median decode3 probe at least this


def idle_rows(trials):
    out = []
    for t in trials:
        r = {"round": t["round"], "kind": t["kind"], "value": t["value"], "before_mhz": t["before_mhz"]}
        if t["kind"] == "idle":
            ramp = t["ramp_ms_mhz"]
            r["first_over_before"] = ramp[0][1] / t["before_mhz"]
            back = [ms for ms, m in ramp if m >= 0.95 * t["before_mhz"]]
            r["back_095_ms"] = back[0] if back else None
            r["ramp_end_ms_mhz"] = ramp[-1]
        else:
            b = t["bursts_t_ms_mhz_busy_ms"]
            tail = [x[1] for x in b if x[0] >= 10_000]
            r["median_after_10s_over_before"] = st.median(tail) / t["before_mhz"]
            r["bursts"] = len(b)
            r["first_low_s"] = next((x[0] / 1e3 for x in b if x[1] < 0.6 * t["before_mhz"]), None)
        out.append(r)
    return out


def run_stats(d, w):
    dec = [x["mhz"] for x in d["launches"] if x["kernel"] == "decode3" and x["mhz"]]
    return {
        "gbs": d["bytes"] / d["kernel_s"] / 1e9,
        "gws": w["quantized_weights"] / d["kernel_s"] / 1e9,
        "kernel_s": d["kernel_s"],
        "mhz_med": st.median(dec),
        "full_share": sum(m >= FULL_MHZ for m in dec) / len(dec),
    }


def keep_delay(plain, keep, below_s=50e-6):
    """Median extra time of launches under below_s in the plain run, matched by position (same file, same order)."""
    a, b = plain["launches"], keep["launches"]
    assert [x["kernel"] for x in a] == [x["kernel"] for x in b]
    return st.median(y["s"] - x["s"] for x, y in zip(a, b, strict=True) if x["s"] < below_s)


def fit(datas):
    """Per kernel, a least-squares line time = fixed + per_element * elements over every launch of the given runs."""
    pts = collections.defaultdict(list)
    for d in datas:
        for x in d["launches"]:
            pts[x["kernel"]].append((x.get("symbols") or x["items"], x["s"]))
    out = {}
    for k, v in pts.items():
        n = np.array([a for a, _ in v], float)
        t = np.array([b for _, b in v])
        c, *_ = np.linalg.lstsq(np.stack([np.ones_like(n), n], 1), t, rcond=None)
        out[k] = (float(c[0]), float(c[1]))
    return out


def predict(coef, d):
    fixed = sum(coef[x["kernel"]][0] for x in d["launches"])
    return fixed + sum(coef[x["kernel"]][1] * (x.get("symbols") or x["items"]) for x in d["launches"]), fixed


def main():
    T = load(f"{D}/trials.json")
    rows = idle_rows(T["trials"])
    L = [f"clock_idle.py: {T['meta']}", "", "idle: first probe / before, ramp back to 0.95 (ms), last ramp probe"]
    for r in sorted((r for r in rows if r["kind"] == "idle"), key=lambda r: (r["value"], r["round"])):
        L.append(
            f"  idle {r['value']:3d} s round {r['round']}: {r['first_over_before']:.3f}  back {r['back_095_ms']}"
            f"  end {r['ramp_end_ms_mhz']}"
        )
    L.append("duty: median burst-start clock after 10 s / before; first burst under 0.6 of before (s)")
    for r in sorted((r for r in rows if r["kind"] == "duty"), key=lambda r: (r["value"], r["round"])):
        L.append(
            f"  {r['value']:3d} ms every {T['meta']['period_ms']} ms round {r['round']}: "
            f"{r['median_after_10s_over_before']:.3f}  first low {r['first_low_s']}"
        )
    W = {m: load(f"{D}/weights_{m}.json") for m in MODELS}
    runs = {}
    for m in MODELS:
        for mode in ("plain", "keep"):
            runs[(m, mode)] = [(p, load(p)) for p in sorted(glob.glob(f"{D}/r*_{m}_{mode}.json"))]
    L += ["", "runs: GB/s of GGUF bytes and G quantized weights per kernel second, decode3 probe median"]
    stats = {}
    for (m, mode), rs in runs.items():
        s = [run_stats(d, W[m]) for _, d in rs]
        stats[(m, mode)] = s
        each = ", ".join(f"{x['gbs']:.3f}/{x['gws']:.3f}@{x['mhz_med']:.0f}" for x in s)
        L.append(f"  {m:10s} {mode:5s} bytes/weight {W[m]['quantized_bytes'] / W[m]['quantized_weights']:.4f}: {each}")
    L.append(f"ratios 8B / 1B, medians over runs at full clock (decode3 probe >= {FULL_MHZ} MHz)")
    ratios = {}
    for fmt in ("IQ4_XS", "Q8_0"):
        for mode in ("plain", "keep"):
            a = [x for x in stats[(f"8B_{fmt}", mode)] if x["mhz_med"] >= FULL_MHZ]
            b = [x for x in stats[(f"1B_{fmt}", mode)] if x["mhz_med"] >= FULL_MHZ]
            if a and b:
                r = {k: st.median(x[k] for x in a) / st.median(x[k] for x in b) for k in ("gbs", "gws")}
                r["runs"] = [len(a), len(b)]
                ratios[f"{fmt}_{mode}"] = r
                L.append(
                    f"  {fmt:6s} {mode:5s}: GB/s {r['gbs']:.3f}, weights/s {r['gws']:.3f} (runs {len(a)} / {len(b)})"
                )
    L.append("decode3 on q streams of 16.8-58.7 M symbols, plain runs at full clock: G symbols/s (median of launches)")
    sym = {}
    for m in ("1B_IQ4_XS", "8B_IQ4_XS"):
        v = [
            x["symbols"] / x["s"] / 1e9
            for _, d in runs[(m, "plain")]
            for x in d["launches"]
            if x["kernel"] == "decode3"
            and x["mhz"]
            and x["mhz"] >= FULL_MHZ
            and 16_777_216 <= x["symbols"] <= 58_720_256
        ]
        sym[m] = st.median(v)
        L.append(f"  {m}: {sym[m]:.3f} ({len(v)} launches)")
    L.append(f"  8B / 1B: {sym['8B_IQ4_XS'] / sym['1B_IQ4_XS']:.3f}")
    L.append("keep-alive: median extra time of launches under 0.05 ms in the plain run (ms), per round")
    delays = {}
    for m in MODELS:
        dl = [keep_delay(p, k) * 1e3 for (_, p), (_, k) in zip(runs[(m, "plain")], runs[(m, "keep")], strict=True)]
        delays[m] = dl
        L.append(f"  {m:10s}: " + ", ".join(f"{x:.3f}" for x in dl))
    L.append(
        "one line per kernel (time = fixed + per element), fitted on 1B and 8B runs together (plain: runs with 99% of probes at full clock)"
    )
    fits = {}
    for fmt, mode in (("IQ4_XS", "plain"), ("IQ4_XS", "keep"), ("Q8_0", "keep")):
        sel = {
            m: [d for _, d in runs[(m, mode)] if mode == "keep" or run_stats(d, W[m])["full_share"] >= 0.99]
            for m in (f"1B_{fmt}", f"8B_{fmt}")
        }
        coef = fit([d for v in sel.values() for d in v])
        fixed_ms = {k: round(c[0] * 1e3, 4) for k, c in coef.items()}
        L.append(f"  {fmt} {mode}: fixed per launch (ms) {fixed_ms}")
        res = []
        for m, ds in sel.items():
            for d in ds:
                pr, fx = predict(coef, d)
                res.append({"model": m, "measured_s": d["kernel_s"], "model_s": pr, "fixed_s": fx})
                L.append(f"    {m}: measured {d['kernel_s']:.3f} s, model {pr:.3f} s, fixed part {fx:.3f} s")
        fits[f"{fmt}_{mode}"] = {"coef": coef, "runs": res}
    L += ["", "nvidia-smi, 4 Hz (throttle reasons, last byte: 00 none, 01 GPU idle):"]
    L += monitor(f"{D}/run_idle_rate.log", f"{D}/gpu_monitor_idle.csv")
    text = "\n".join(L)
    print(text)
    with open(f"{D}/table.txt", "w") as f:
        f.write(text + "\n")
    with open(f"{D}/table.json", "w") as f:
        json.dump(
            {
                "idle": rows,
                "ratios": ratios,
                "keep_delay_ms": delays,
                "decode3_gsym_s": sym,
                "runs": {f"{m}_{mode}": s for (m, mode), s in stats.items()},
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
