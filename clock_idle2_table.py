"""Table of the idle-only rounds of RESULTS section 22 (PREDICTIONS I1-I3) from results/clock_idle2/: per trial, the
first probe after the sleep, the time the ramp takes back to 0.95 of before, and the P-states and SM clocks nvidia-smi
logged during the sleep (4 Hz; its local timestamps aligned to the trials' start times by the whole-hour offset
between the log's first UTC time and the monitor's first sample). Writes results/clock_idle2/table.{txt,json}."""

import collections
import csv
import datetime as dt
import json

D = "results/clock_idle2"


def monitor_samples():
    with open(f"{D}/gpu_monitor_idle2.csv") as f:
        rows = list(csv.reader(f))[1:]
    out = []
    for r in rows:
        try:
            t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
            out.append((t, int(r[1].split()[0]), r[7].strip()))
        except (ValueError, IndexError):
            continue
    return out


def main():
    with open(f"{D}/trials.json") as f:
        T = json.load(f)
    S = monitor_samples()
    with open(f"{D}/run_idle2.log") as f:
        start_utc = dt.datetime.strptime(f.readline().split()[0], "%Y-%m-%dT%H:%M:%SZ")
    off = dt.timedelta(hours=round((S[0][0] - start_utc).total_seconds() / 3600))  # local - UTC
    rows = []
    for t in T["trials"]:
        ramp = t["ramp_ms_mhz"]
        back = next((ms for ms, m in ramp if m >= 0.95 * t["before_mhz"]), None)
        t0 = dt.datetime.fromtimestamp(t["t_start_unix"], dt.UTC).replace(tzinfo=None) + off
        t1 = t0 + dt.timedelta(seconds=t["slept_s"])
        during = [x for x in S if t0 <= x[0] <= t1]
        ps = collections.Counter(x[2] for x in during)
        first_low = next(((x[0] - t0).total_seconds() for x in during if x[2] != "P0"), None)
        rows.append(
            {
                "round": t["round"],
                "idle_s": t["value"],
                "first_over_before": ramp[0][1] / t["before_mhz"],
                "dropped": ramp[0][1] <= 0.6 * t["before_mhz"],
                "back_095_ms": back,
                "pstates_during": dict(ps),
                "first_non_p0_s": first_low,
                "samples": len(during),
            }
        )
    L = [
        (
            "idle-only trials: first probe / before; ramp back to 0.95 (ms); P-states during the sleep (4 Hz samples);"
            " first sample not in P0 (s after the sleep began)"
        )
    ]
    for r in sorted(rows, key=lambda r: (r["idle_s"], r["round"])):
        L.append(
            f"  idle {r['idle_s']:3d} s round {r['round']}: {r['first_over_before']:.3f} back {r['back_095_ms']}"
            f"  {r['pstates_during']}  first non-P0 {r['first_non_p0_s']}"
        )
    L.append("")
    for s in sorted({r["idle_s"] for r in rows}):
        rs = [r for r in rows if r["idle_s"] == s]
        dropped = [r for r in rs if r["dropped"]]
        backs = sorted(r["back_095_ms"] for r in dropped if r["back_095_ms"] is not None)
        L.append(f"  idle {s:3d} s: dropped in {len(dropped)} of {len(rs)}; ramp back to 0.95 (ms) {backs}")
    text = "\n".join(L)
    print(text)
    with open(f"{D}/table.txt", "w") as f:
        f.write(text + "\n")
    with open(f"{D}/table.json", "w") as f:
        json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    main()
