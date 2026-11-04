"""Kernels v4 candidates on real streams (RESULTS section 23, PREDICTIONS V1-V6). CUDA (cupy) only.

Restores each container once with kernels v3 and keeps the arguments of its largest decode3 launches (q streams of
at least MIN_SYMBOLS symbols, up to KEEP per container, distinct sizes first). Then, per kept stream and round, runs
decode3 and every v4 candidate in a shuffled order, each timed with CUDA events after a clock probe (clock_probe.py's
kernel), and checks each output against decode3's. Then the occupancy sweep: decode3 and decode4p launched with extra
dynamic shared memory so fewer work-groups fit on an SM (resident work-groups from the driver's occupancy query).

    python gpu_v4_bench.py A.gqz B.gqz ... --json results/gpu_v4/bench.json
"""

import argparse
import json
import math
import random
import time

import cupy as cp
import numpy as np

import gpu_decode as gd
from clock_probe import PROBE_CYCLES
from clock_probe import SRC as PROBE_SRC

MIN_SYMBOLS = 1 << 20
KEEP = 4
VARIANTS = ("decode3", *gd.V4)
SWEEP_BYTES = (0, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 40448)  # static + extra at most 48 KiB


class Recorder(gd.Cupy):
    """Cupy backend that keeps the arguments of decode3 launches on large streams."""

    def __init__(self, keep):
        super().__init__(0, 3)
        self.kept, self.keep = [], keep

    def run(self, name, n, *args):
        super().run(name, n, *args)
        big = name == "decode3" and int(args[4]) >= MIN_SYMBOLS and len(self.kept) < self.keep
        if big and int(args[4]) not in {int(x[4]) for x in self.kept}:  # one stream per size
            self.kept.append(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", required=True)
    ap.add_argument("--tmp", default="restored_bench.gguf", help="where each container is restored once")
    a = ap.parse_args()
    pm = cp.RawModule(code=PROBE_SRC)
    probe, spin = pm.get_function("probe"), pm.get_function("spin")
    pout = cp.zeros(2, cp.uint64)

    def mhz():
        probe((1,), (1,), (pout, np.uint64(PROBE_CYCLES)))
        c, ns = (int(x) for x in cp.asnumpy(pout))
        return c * 1e3 / ns

    def warm(s=0.5):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < s:
            spin((6,), (32,), (np.uint64(5_000_000),))
            cp.cuda.Device().synchronize()

    rng = random.Random(a.seed)
    mod = gd.Cupy(0, 3).mod
    attrs = {}
    rows, sweep = [], []
    for src in a.src:
        rec = Recorder(KEEP)
        gd.restore(src, a.tmp, rec)
        for si, args in enumerate(rec.kept):
            nb, B, n = int(args[2]), int(args[3]), int(args[4])
            ref = None
            for r in range(a.rounds):
                order = list(VARIANTS)
                rng.shuffle(order)
                warm()
                for v in order:
                    f = mod.get_function(v)
                    attrs.setdefault(v, {k: getattr(f, k, None) for k in ("num_regs", "shared_size_bytes")})
                    out = cp.empty(max(1, n), cp.uint16)
                    out.view(cp.uint8).fill(gd.POISON)
                    items = math.ceil(nb / gd.PER_ITEM.get(v, 1))
                    m = mhz()
                    s, e = cp.cuda.Event(), cp.cuda.Event()
                    s.record()
                    f((math.ceil(items / 64),), (64,), (*args[:-1], out))
                    e.record()
                    e.synchronize()
                    t = cp.cuda.get_elapsed_time(s, e) * 1e-3
                    if v == "decode3" and ref is None:
                        ref = out
                    equal = bool(cp.array_equal(out, ref)) if ref is not None and v != "decode3" else None
                    rows.append(
                        {
                            "file": src,
                            "stream": si,
                            "symbols": n,
                            "blocks": nb,
                            "B": B,
                            "round": r,
                            "kernel": v,
                            "s": t,
                            "mhz": m,
                            "equal_to_decode3": equal,
                        }
                    )
            if si == 0:  # occupancy sweep on the first kept stream of each container
                for v in ("decode3", "decode4p"):
                    f = mod.get_function(v)
                    for X in SWEEP_BYTES:
                        try:
                            res = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(f.ptr, 64, X)
                        except Exception:  # noqa: BLE001
                            res = None
                        for r in range(a.rounds):
                            warm(0.2)
                            out = cp.empty(max(1, n), cp.uint16)
                            m = mhz()
                            s, e = cp.cuda.Event(), cp.cuda.Event()
                            s.record()
                            f((math.ceil(nb / 64),), (64,), (*args[:-1], out), shared_mem=X)
                            e.record()
                            e.synchronize()
                            sweep.append(
                                {
                                    "file": src,
                                    "symbols": n,
                                    "B": B,
                                    "kernel": v,
                                    "extra_shared": X,
                                    "resident_wg_per_sm": res,
                                    "round": r,
                                    "mhz": m,
                                    "s": cp.cuda.get_elapsed_time(s, e) * 1e-3,
                                }
                            )
            print(f"{src} stream {si}: {n} symbols, B {B} done", flush=True)
        del rec
        cp.get_default_memory_pool().free_all_blocks()
    props = cp.cuda.runtime.getDeviceProperties(0)
    meta = {
        "gpu": props["name"].decode(),
        "sms": props["multiProcessorCount"],
        "cupy": cp.__version__,
        "rounds": a.rounds,
        "seed": a.seed,
        "min_symbols": MIN_SYMBOLS,
        "keep": KEEP,
        "attrs": attrs,
    }
    with open(a.json, "w") as fj:
        json.dump({"meta": meta, "rows": rows, "sweep": sweep}, fj, indent=1)


if __name__ == "__main__":
    main()
