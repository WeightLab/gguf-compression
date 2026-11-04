"""Long waits and low duty cycles (RESULTS section 22, PREDICTIONS L1-L5). CUDA (cupy) only.

Section 20 found that one host wait of up to 2 s after 1 s of load does not lower the SM clock. Section 19's drop
(607 MHz) came from runs idle most of the time for tens of seconds. Two patterns, each after WARM_S of spin kernels
on 6 blocks and a probe ("before"):

- idle: one host sleep of IDLE_S seconds, then PROBES probes each followed by a SPIN_MS spin kernel (the ramp);
- duty: DUTY_S seconds of bursts every PERIOD_MS: a probe, then a spin kernel of k ms, then a host sleep for the rest
  of the period (k in DUTY_MS); the probe at the start of each burst gives the clock the burst starts at.

Rounds in a shuffled order (seeded). The probe is clock_probe.py's.

    python clock_idle.py --rounds 2 --json results/clock_idle/trials.json
"""

import argparse
import json
import random
import time

import cupy as cp
import numpy as np

from clock_probe import PROBE_CYCLES, SRC

IDLE_S = (5, 10, 20, 40, 80)
DUTY_MS = (1, 10, 100, 400)
PERIOD_MS = 800
DUTY_S = 30
WARM_S = 1.0
SPIN_MS = 2.0
PROBES = 150


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", required=True)
    ap.add_argument("--idle-only", action="store_true", help="the idle trials only (no duty cycles)")
    ap.add_argument("--probes", type=int, default=PROBES, help="probes in the ramp after an idle period")
    a = ap.parse_args()
    mod = cp.RawModule(code=SRC)
    probe, spin = mod.get_function("probe"), mod.get_function("spin")
    out = cp.zeros(2, cp.uint64)

    def mhz():
        probe((1,), (1,), (out, np.uint64(PROBE_CYCLES)))
        c, ns = (int(x) for x in cp.asnumpy(out))  # synchronises
        return c * 1e3 / ns

    def busy(seconds):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for _ in range(10):
                spin((6,), (32,), (np.uint64(5_000_000),))
            cp.cuda.Device().synchronize()

    rng = random.Random(a.seed)
    trials = []
    busy(2.0)
    for r in range(a.rounds):
        conds = [("idle", s) for s in IDLE_S] + ([] if a.idle_only else [("duty", k) for k in DUTY_MS])
        rng.shuffle(conds)
        for kind, v in conds:
            busy(WARM_S)
            before = mhz()
            t_start = time.perf_counter()
            rec = {"round": r, "kind": kind, "value": v, "before_mhz": before, "t_start_unix": time.time()}
            if kind == "idle":
                time.sleep(v)
                t_end = time.perf_counter()
                ramp = []
                for _ in range(a.probes):
                    m = mhz()
                    ramp.append([round((time.perf_counter() - t_end) * 1e3, 3), m])
                    spin((6,), (32,), (np.uint64(int(SPIN_MS * 1e6)),))
                cp.cuda.Device().synchronize()
                rec |= {"slept_s": t_end - t_start, "ramp_ms_mhz": ramp}
                print(f"round {r} idle {v} s: before {before:.0f} MHz, first {ramp[0][1]:.0f}, last {ramp[-1][1]:.0f}")
            else:
                bursts = []
                while time.perf_counter() - t_start < DUTY_S:
                    t0 = time.perf_counter()
                    m = mhz()
                    spin((6,), (32,), (np.uint64(int(v * 1e6)),))
                    cp.cuda.Device().synchronize()
                    bursts.append([round((t0 - t_start) * 1e3, 3), m, round((time.perf_counter() - t0) * 1e3, 3)])
                    rest = PERIOD_MS / 1e3 - (time.perf_counter() - t0)
                    if rest > 0:
                        time.sleep(rest)
                rec |= {"bursts_t_ms_mhz_busy_ms": bursts}
                tail = [b[1] for b in bursts if b[0] >= 10_000]
                print(
                    f"round {r} duty {v} ms / {PERIOD_MS} ms: before {before:.0f} MHz, "
                    f"bursts {len(bursts)}, median after 10 s {float(np.median(tail)):.0f}"
                )
            trials.append(rec)
    dev = cp.cuda.runtime.getDeviceProperties(0)
    meta = {
        "gpu": dev["name"].decode(),
        "cupy": cp.__version__,
        "probe_cycles": PROBE_CYCLES,
        "warm_s": WARM_S,
        "spin_ms": SPIN_MS,
        "probes": a.probes,
        "idle_s": IDLE_S,
        "duty_ms": DUTY_MS,
        "period_ms": PERIOD_MS,
        "duty_s": DUTY_S,
        "seed": a.seed,
    }
    with open(a.json, "w") as f:
        json.dump({"meta": meta, "trials": trials}, f, indent=1)


if __name__ == "__main__":
    main()
