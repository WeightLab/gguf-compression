"""The GPU's SM clock around the decoder's kernels (RESULTS section 19, PREDICTIONS K1-K6). CUDA (cupy) only.

Restores a container with gpu_decode's kernels v3 and, before each decode3 and repack2 launch, runs a
one-thread kernel that counts PROBE_CYCLES clock64 cycles against the globaltimer (ns): the SM clock at that
moment. Options: --gap S sleeps S seconds before each tensor (idle GPU between kernels); --keepalive runs a
one-block spin kernel on its own stream for SPIN_US of every 2 * SPIN_US; --no-probe times the kernels
without probes. --calibrate instead compares the probe with nvidia-smi under a steady spin load.
"""

import argparse
import json
import subprocess
import threading
import time

import numpy as np

import gpu_decode as gd

PROBE_CYCLES = 100_000
SPIN_US = 500

SRC = r"""
extern "C" __global__ void probe(unsigned long long* out, unsigned long long cycles) {
    unsigned long long t0, t1;
    long long c0 = clock64(), c;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { c = clock64(); } while ((unsigned long long)(c - c0) < cycles);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    out[0] = (unsigned long long)(c - c0);
    out[1] = t1 - t0;
}
extern "C" __global__ void spin(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
"""


class Probed(gd.Cupy):
    def __init__(self, device, probe=True):
        super().__init__(device, version=3)
        self.pmod = self.cp.RawModule(code=SRC)
        self.pout = self.cp.zeros(2, self.cp.uint64)
        self.probe_on = probe
        self.tensor = -1
        self.launches = []

    def mhz(self):
        with self.cp.cuda.Stream.null:
            self.pmod.get_function("probe")((1,), (1,), (self.pout, np.uint64(PROBE_CYCLES)))
            cycles, ns = (int(x) for x in self.cp.asnumpy(self.pout))
        return cycles * 1e3 / ns

    def run(self, name, n, *args):
        m = self.mhz() if self.probe_on and name.startswith(("decode3", "repack2")) else None
        k0 = self.kernel_s
        super().run(name, n, *args)
        r = {"tensor": self.tensor, "kernel": name, "items": int(n), "s": self.kernel_s - k0, "mhz": m}
        if name == "decode3":
            r["symbols"] = int(args[4])
        self.launches.append(r)


class KeepAlive(threading.Thread):
    """A one-block spin kernel on its own stream for SPIN_US, then SPIN_US asleep, until stopped."""

    def __init__(self, be):
        super().__init__(daemon=True)
        self.be, self.stop, self.spins = be, threading.Event(), 0

    def run(self):
        cp = self.be.cp
        cp.cuda.Device(0).use()
        spin = self.be.pmod.get_function("spin")
        with cp.cuda.Stream(non_blocking=True) as s:
            while not self.stop.is_set():
                spin((1,), (32,), (np.uint64(SPIN_US * 1000),))
                s.synchronize()
                self.spins += 1
                time.sleep(SPIN_US * 1e-6)


def smi_clock():
    q = "--query-gpu=clocks.sm,utilization.gpu"
    return subprocess.run(
        ["nvidia-smi", q, "--format=csv,noheader"], check=True, capture_output=True, text=True
    ).stdout.strip()


def calibrate(be, seconds=3.0):
    """Probe readings and nvidia-smi samples while one stream keeps the GPU busy with spin kernels."""
    spin = be.pmod.get_function("spin")
    rows = []
    with be.cp.cuda.Stream(non_blocking=True) as s:
        t0 = time.time()
        while time.time() - t0 < seconds:
            for _ in range(20):
                spin((6,), (32,), (np.uint64(5_000_000),))
            time.sleep(0.05)
            rows.append({"t": round(time.time() - t0, 3), "probe_mhz": be.mhz(), "smi": smi_clock()})
            s.synchronize()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--gap", type=float, default=0.0, help="seconds to sleep before each tensor")
    ap.add_argument("--keepalive", action="store_true")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    be = Probed(0, probe=not a.no_probe)
    if a.calibrate:
        with open(a.json, "w") as f:
            json.dump({"backend": be.name, "probe_cycles": PROBE_CYCLES, "rows": calibrate(be)}, f, indent=1)
        return
    tensor = gd.device_tensor

    def paced(be_, f, B):
        be_.tensor += 1
        if a.gap:
            time.sleep(a.gap)
        return tensor(be_, f, B)

    gd.device_tensor = paced
    ka = KeepAlive(be) if a.keepalive else None
    if ka:
        ka.start()
    r = gd.restore(a.src, a.dst, be)
    if ka:
        ka.stop.set()
        ka.join()
    r.update(
        gap_s=a.gap,
        keepalive=a.keepalive,
        keepalive_spins=ka.spins if ka else 0,
        probe=not a.no_probe,
        probe_cycles=PROBE_CYCLES,
        spin_us=SPIN_US,
        launches=be.launches,
    )
    with open(a.json, "w") as f:
        json.dump(r, f, indent=1)
    print(
        f"{a.src}: {r['bytes'] / r['kernel_s'] / 1e9:.3f} GB/s, kernel {r['kernel_s']:.3f} s, wall {r['wall_s']:.1f} s"
    )


if __name__ == "__main__":
    main()
