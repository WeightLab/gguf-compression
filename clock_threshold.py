"""The driver's clock thresholds (RESULTS section 20, PREDICTIONS T1-T5). CUDA (cupy) only.

Section 19 showed the SM clock falls while the GPU waits between kernels. This measures how long a wait must be
and how fast the clock comes back. One trial: WARM_S of spin kernels on 6 blocks (the GPU busy), a probe (the
clock before the wait), then a host sleep of the gap, then PROBES probes with a SPIN_MS spin kernel before each:
the clock at the end of the wait and while load resumes. Gaps in GAPS_MS, each round in a shuffled order (seeded).
The probe is clock_probe.py's: a one-thread kernel counting PROBE_CYCLES clock64 cycles against globaltimer.

    python clock_threshold.py --rounds 3 --json results/clock_threshold/trials.json
"""

import argparse
import json
import random
import time

import cupy as cp
import numpy as np

from clock_probe import PROBE_CYCLES, SRC

GAPS_MS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
WARM_S = 1.0
SPIN_MS = 2.0
PROBES = 150  # about 300 ms of load after the wait


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", required=True)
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
    busy(2.0)  # leave the start-up state before the first trial
    for r in range(a.rounds):
        gaps = list(GAPS_MS)
        rng.shuffle(gaps)
        for g in gaps:
            busy(WARM_S)
            before = mhz()
            t_sleep = time.perf_counter()
            time.sleep(g / 1000)
            t_end = time.perf_counter()
            ramp = []
            for _ in range(PROBES):
                m = mhz()
                ramp.append([round((time.perf_counter() - t_end) * 1e3, 3), m])
                spin((6,), (32,), (np.uint64(int(SPIN_MS * 1e6)),))
            cp.cuda.Device().synchronize()
            trials.append(
                {
                    "round": r,
                    "gap_ms": g,
                    "slept_ms": (t_end - t_sleep) * 1e3,
                    "before_mhz": before,
                    "ramp_ms_mhz": ramp,
                }
            )
            print(f"round {r} gap {g} ms: before {before:.0f} MHz, first {ramp[0][1]:.0f}, last {ramp[-1][1]:.0f}")
    dev = cp.cuda.runtime.getDeviceProperties(0)
    meta = {
        "gpu": dev["name"].decode(),
        "cupy": cp.__version__,
        "probe_cycles": PROBE_CYCLES,
        "warm_s": WARM_S,
        "spin_ms": SPIN_MS,
        "probes": PROBES,
        "gaps_ms": GAPS_MS,
        "seed": a.seed,
    }
    with open(a.json, "w") as f:
        json.dump({"meta": meta, "trials": trials}, f, indent=1)


if __name__ == "__main__":
    main()
