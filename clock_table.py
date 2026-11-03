"""Tables of RESULTS section 19 from results/clock/ (clock_probe.py runs): rate, probed SM clock, rate per cycle."""

import csv
import datetime as dt
import glob
import json
import os
import statistics as st

D = "results/clock"
CONDS = ["1B_plain", "8B_plain", "1B_gap", "8B_keep", "1B_keep", "1B_noprobe", "8B_noprobe"]
SIZE = 16_777_216  # the q stream size both models have (1B ffn, 8B attn_q and attn_output)


def load(path):
    with open(path) as f:
        return json.load(f)


def stats(d):
    dec = [x for x in d["launches"] if x["kernel"] == "decode3"]
    probed = [x for x in dec if x["mhz"]]
    out = {"gbs": d["bytes"] / d["kernel_s"] / 1e9, "kernel_s": d["kernel_s"], "wall_s": d["wall_s"]}
    if probed:
        out["mhz_med"] = st.median(x["mhz"] for x in probed)
        out["mhz_tw"] = sum(x["mhz"] * x["s"] for x in probed) / sum(x["s"] for x in probed)
        q = [x for x in probed if x["symbols"] == SIZE]
        out["sym_per_cycle"] = st.median(x["symbols"] / (x["s"] * x["mhz"] * 1e6) for x in q)
        out["gsym_s"] = st.median(x["symbols"] / x["s"] / 1e9 for x in q)
        rep = [x for x in d["launches"] if x["kernel"].startswith("repack2") and x["mhz"]]
        out["repack_per_cycle"] = st.median(x["items"] / (x["s"] * x["mhz"] * 1e6) for x in rep if x["items"] == SIZE)
    return out


def monitor(log=f"{D}/run_clock.log", csv_path=f"{D}/gpu_monitor_clock.csv"):
    """Per run, from the 4 Hz nvidia-smi log: median SM clock while busy, P-states, throttle reasons while busy."""
    runs = []
    with open(log) as f:
        for line in f:
            p = line.split()
            if len(p) > 2 and p[2] in ("IDENTICAL", "DIFFERENT", "exit"):  # "exit": a step without a restore
                runs.append((p[0], p[1]))
    with open(csv_path) as f:
        rows = list(csv.reader(f))[1:]
    samples = []
    for r in rows:
        try:
            t = dt.datetime.strptime(r[0].strip()[:19], "%Y/%m/%d %H:%M:%S")
            samples.append((t, int(r[1].split()[0]), int(r[3].split()[0]), r[7].strip(), r[8].strip()))
        except (ValueError, IndexError):
            continue
    day = samples[0][0].date()
    # the monitor writes local time, the log UTC: the offset is the first sample's whole-hour difference
    first = dt.datetime.combine(day, dt.time.fromisoformat(runs[0][0]))
    off = dt.timedelta(hours=round((samples[0][0] - first).total_seconds() / 3600))
    out, prev = [], samples[0][0]
    for hms, tag in runs:
        t = dt.datetime.combine(day, dt.time.fromisoformat(hms)) + off
        w = [x for x in samples if prev < x[0] <= t]
        busy = [x for x in w if x[2] > 0]
        sm = st.median(x[1] for x in busy) if busy else 0
        pst = ",".join(sorted({x[3] for x in w}))
        thr = ",".join(sorted({x[4][-2:] for x in busy}))
        out.append(
            f"{tag:16s} busy samples {len(busy):4d}  SM median while busy {sm:6.0f} MHz  P-states {pst:10s} reasons {thr}"
        )
        prev = t
    return out


def main():
    lines = []
    for tag in ("calibrate", "calibrate_end"):
        p = f"{D}/{tag}.json"
        if os.path.exists(p):
            rows = load(p)["rows"][3:]
            pr = st.median(r["probe_mhz"] for r in rows)
            smi = st.median(int(r["smi"].split()[0]) for r in rows)
            lines.append(f"{tag}: probe median {pr:.1f} MHz, nvidia-smi median {smi} MHz, ratio {pr / smi:.4f}")
    lines.append("")
    hdr = "condition    runs  GB/s (median, each run)             decode3 MHz med / time-weighted  "
    lines.append(hdr + "G sym/s 16.8M q   sym/cycle   repack items/cycle")
    med = {}
    for c in CONDS:
        fs = sorted(glob.glob(f"{D}/r*_{c}.json"))
        if not fs:
            continue
        s = [stats(load(f)) for f in fs]
        m = {k: st.median(x[k] for x in s) for k in s[0]}
        med[c] = m
        each = " ".join(f"{x['gbs']:.3f}" for x in s)
        row = f"{c:12s} {len(s):4d}  {m['gbs']:.3f} ({each})".ljust(52)
        if "mhz_med" in m:
            row += f"{m['mhz_med']:7.1f} / {m['mhz_tw']:7.1f}           {m['gsym_s']:.3f}            "
            row += f"{m['sym_per_cycle']:.4f}      {m['repack_per_cycle']:.3f}"
        lines.append(row)
    lines.append("")

    def ratio(a, b, k):
        if a in med and b in med and k in med[a]:
            lines.append(f"{a} / {b}, {k}: {med[a][k] / med[b][k]:.3f}")

    for k in ("gbs", "mhz_med", "mhz_tw", "sym_per_cycle", "repack_per_cycle"):
        ratio("8B_plain", "1B_plain", k)
    for k in ("gbs", "mhz_med", "mhz_tw"):
        ratio("1B_gap", "1B_plain", k)
    for k in ("gbs", "mhz_med", "sym_per_cycle"):
        ratio("8B_keep", "1B_keep", k)
    ratio("8B_noprobe", "1B_noprobe", "gbs")
    lines += ["", "nvidia-smi, 4 Hz (throttle reasons, last byte: 00 none, 01 GPU idle):"] + monitor()
    text = "\n".join(lines)
    print(text)
    with open(f"{D}/table.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
