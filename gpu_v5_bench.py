"""Kernels v4 round 2 on real streams (RESULTS section 23, PREDICTIONS V7-V11). CUDA (cupy) only.

As gpu_v4_bench.py, but each stream is measured at the moment the restore decodes it, so no stream's buffers are
kept (round 1 kept up to four and filled the 8B runs' device memory). For each decode3 launch of a q stream of at
least MIN_SYMBOLS symbols (up to KEEP per container, one per size): decode3 and every candidate in a shuffled order,
ROUNDS times, each after a clock probe, timed with CUDA events, checked against decode3's output; free device memory
recorded on every row. Compiler attributes of every kernel (registers, local memory = spills) in the metadata.

    python gpu_v5_bench.py A.gqz B.gqz ... --json results/gpu_v4/bench2.json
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

MIN_SYMBOLS = 1 << 24
KEEP = 3
VARIANTS = ("decode3", "decode4p", "decode5_32", "decode5_16", "decode5_32r", "decode5_16r")


class InlineBench(gd.Cupy):
    def __init__(self, rounds, rng, rows, src, variants=VARIANTS):
        super().__init__(0, 3)
        self.variants = ("decode3", *[v for v in variants if v != "decode3"])
        self.rounds, self.rng, self.rows, self.src, self.sizes = rounds, rng, rows, src, set()
        pm = cp.RawModule(code=PROBE_SRC)
        self.probe, self.spin = pm.get_function("probe"), pm.get_function("spin")
        self.pout = cp.zeros(2, cp.uint64)

    def mhz(self):
        self.probe((1,), (1,), (self.pout, np.uint64(PROBE_CYCLES)))
        c, ns = (int(x) for x in cp.asnumpy(self.pout))
        return c * 1e3 / ns

    def warm(self, s=0.3):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < s:
            self.spin((6,), (32,), (np.uint64(5_000_000),))
            cp.cuda.Device().synchronize()

    def run(self, name, n, *args):
        super().run(name, n, *args)
        if name != "decode3" or int(args[4]) < MIN_SYMBOLS or len(self.sizes) >= KEEP or int(args[4]) in self.sizes:
            return
        self.sizes.add(int(args[4]))
        nb, B, ns = int(args[2]), int(args[3]), int(args[4])
        ref = args[-1]
        for r in range(self.rounds):
            order = list(self.variants)
            self.rng.shuffle(order)
            self.warm()
            for v in order:
                f = self.mod.get_function(v)
                out = cp.empty(max(1, ns), cp.uint16)
                out.view(cp.uint8).fill(gd.POISON)
                items = math.ceil(nb / gd.PER_ITEM.get(v, 1))
                m = self.mhz()
                s, e = cp.cuda.Event(), cp.cuda.Event()
                s.record()
                kargs = list(args[:-1])
                if v in ("diag_notable", "diag_nothing"):  # the stream's mean code length, rounded down
                    kargs[5] = np.uint32(max(1, (int(args[0].size) * 32 - 128) // ns))
                f((math.ceil(items / 64),), (64,), (*kargs, out))
                e.record()
                e.synchronize()
                free, total = cp.cuda.runtime.memGetInfo()
                self.rows.append(
                    {
                        "file": self.src,
                        "symbols": ns,
                        "blocks": nb,
                        "B": B,
                        "round": r,
                        "kernel": v,
                        "s": cp.cuda.get_elapsed_time(s, e) * 1e-3,
                        "mhz": m,
                        "equal_to_decode3": bool(cp.array_equal(out, ref)),
                        "free_bytes": free,
                        "total_bytes": total,
                    }
                )
                del out
        print(f"{self.src}: stream of {ns} symbols, B {B} done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", required=True)
    ap.add_argument("--tmp", default="restored_bench.gguf")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), help="kernels after decode3 (diag_*: diagnostics)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    attrs = {}
    for src in a.src:
        be = InlineBench(a.rounds, rng, rows, src, a.variants)
        for v in be.variants:
            f = be.mod.get_function(v)
            attrs[v] = {k: getattr(f, k, None) for k in ("num_regs", "shared_size_bytes", "local_size_bytes")}
        gd.restore(src, a.tmp, be)
        del be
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
        json.dump({"meta": meta, "rows": rows}, fj, indent=1)


if __name__ == "__main__":
    main()
