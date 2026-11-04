"""GPU decoder for GQZ2 containers (gguf_pack.py): restores the GGUF file with the kernels of gpu_kernels.py,
through OpenCL (pyopencl: Intel, AMD, NVIDIA, pocl) or CUDA/HIP (cupy).

The host reads the container's headers, code tables and the small index headers, and turns each code table
into the decoder's tables (window table, canonical first codes); the index fields, superblock offsets,
escapes and streams go to the device as written, and every block start, symbol and output byte is computed
there. A constant field is filled on the host (one value). The restored tensors are copied back and written
with the raw chunks; with --check-cpu each tensor is also decoded by gguf_pack.decode_tensor and compared.

    python gpu_decode.py IN.gqz OUT.gguf [--backend opencl|cupy] [--device N] [--check-cpu] [--json X.json]
"""

import argparse
import json
import math
import struct
import sys
import time

import numpy as np

import gguf_pack as gp
from gguf_pack import zstd
from gpu_kernels import LUT_BITS, MAX_B2, SRC
from q8_measure import canonical_codes

KIND_FIELDS = {  # repack kernel and its field arguments, in order
    "Q8_0": ("repack_q8_0", ["q", "d"]),
    "Q6_K": ("repack_q6_k", ["q", "scales", "d"]),
    "Q4_K": ("repack_q4_k", ["q", "scales", "mins", "d", "dmin"]),
    "Q5_K": ("repack_q5_k", ["q", "scales", "mins", "d", "dmin"]),
    "IQ4_XS": ("repack_iq4_xs", ["q", "scales", "d"]),
    "TQ2_0": ("repack_tq2_0", ["q", "d"]),
    "F16": ("repack_f16", ["q", "m"]),
    "BF16": ("repack_bf16", ["q", "m"]),
}
ITEMS2 = {
    "Q8_0": 32,
    "Q6_K": 64,
    "Q4_K": 128,
    "Q5_K": 32,
    "IQ4_XS": 128,
    "TQ2_0": 64,
    "F16": 1,
    "BF16": 1,
}  # v2 work-items per block
DIGITS = np.array([(v // 3**r) % 3 for v in range(243) for r in range(5)], np.uint8)  # repack2_tq2_0's table
BYTES = {"Q8_0": 34, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "IQ4_XS": 136, "TQ2_0": 66, "F16": 2, "BF16": 2}
PAD = b"\0" * 8
POISON = 0xA5  # fill byte of every device buffer before a kernel writes it


# ---------- backends ----------


class OpenCL:
    def __init__(self, device, version=1):
        self.version = version
        import pyopencl as cl

        self.cl = cl
        devs = [d for p in cl.get_platforms() for d in p.get_devices()]
        self.dev = devs[device]
        self.ctx = cl.Context([self.dev])
        self.q = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.prg = cl.Program(self.ctx, SRC).build()
        self.kernels = {k.function_name: k for k in self.prg.all_kernels()}
        self.kernel_s = 0.0
        self.per_kernel = {}
        self.name = f"OpenCL {self.dev.platform.name} / {self.dev.name}"

    def up(self, a):
        a = np.ascontiguousarray(a)
        mf = self.cl.mem_flags
        return self.cl.Buffer(
            self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a if a.nbytes else np.zeros(1, np.uint8)
        )

    def empty(self, n, dtype):
        """A device buffer filled with POISON bytes, so a value a kernel fails to write cannot pass for a right
        one left by an earlier run (2026-10-31: cupy's pool hid two mutants that way)."""
        nbytes = max(1, n * np.dtype(dtype).itemsize)
        buf = self.cl.Buffer(self.ctx, self.cl.mem_flags.READ_WRITE, nbytes)
        self.cl.enqueue_fill_buffer(self.q, buf, np.uint8(POISON), 0, nbytes).wait()
        return buf

    def run(self, name, n, *args):
        ev = self.kernels[name](self.q, (math.ceil(n / 64) * 64,), (64,), *args)
        ev.wait()
        dt = (ev.profile.end - ev.profile.start) * 1e-9
        self.kernel_s += dt
        self.per_kernel[name] = self.per_kernel.get(name, 0.0) + dt

    def down(self, buf, n, dtype):
        out = np.empty(n, dtype)
        self.cl.enqueue_copy(self.q, out, buf).wait()
        return out

    @staticmethod
    def u32(x):
        return np.uint32(x)

    @staticmethod
    def u64(x):
        return np.uint64(x)


class Cupy:
    def __init__(self, device, version=1):
        self.version = version
        import cupy as cp

        self.cp = cp
        cp.cuda.Device(device).use()
        self.mod = cp.RawModule(code=SRC)
        self.attrs = {}
        self.kernel_s = 0.0
        self.per_kernel = {}
        props = cp.cuda.runtime.getDeviceProperties(device)
        self.name = f"cupy {'HIP' if cp.cuda.runtime.is_hip else 'CUDA'} / {props['name'].decode()}"

    def up(self, a):
        a = np.ascontiguousarray(a)
        return self.cp.asarray(a if a.nbytes else np.zeros(1, np.uint8))

    def empty(self, n, dtype):
        """As OpenCL.empty: filled with POISON bytes (cupy's memory pool reuses blocks)."""
        a = self.cp.empty(max(1, n), dtype)
        a.view(self.cp.uint8).fill(POISON)
        return a

    def run(self, name, n, *args):
        f = self.mod.get_function(name)
        if name not in self.attrs:  # registers and static shared memory, from the driver
            self.attrs[name] = {
                k: getattr(f, k, None)
                for k in ("num_regs", "shared_size_bytes", "max_threads_per_block", "local_size_bytes")
            }
        s, e = self.cp.cuda.Event(), self.cp.cuda.Event()
        s.record()
        f((math.ceil(n / 64),), (64,), args)
        e.record()
        e.synchronize()
        dt = self.cp.cuda.get_elapsed_time(s, e) * 1e-3
        self.kernel_s += dt
        self.per_kernel[name] = self.per_kernel.get(name, 0.0) + dt

    def down(self, buf, n, dtype):
        return self.cp.asnumpy(buf)[:n].view(dtype) if buf.dtype != np.dtype(dtype) else self.cp.asnumpy(buf)[:n]

    @staticmethod
    def u32(x):
        return np.uint32(x)

    @staticmethod
    def u64(x):
        return np.uint64(x)


# ---------- decoding on the device ----------


def code_tables(lengths):
    """Window table (symbol << 5 | length) for codes up to LUT_BITS bits, and per-length canonical tables."""
    lengths = np.asarray(lengths, np.int64)
    maxl = int(lengths.max())
    lb = min(maxl, LUT_BITS)
    codes = canonical_codes(lengths)
    lut = np.zeros(1 << lb, np.uint32)
    first = np.zeros(26, np.uint32)
    rank = np.zeros(26, np.uint32)
    count = np.zeros(26, np.uint32)
    order = sorted((int(l), s) for s, l in enumerate(lengths) if l > 0)
    for r, (l, s) in enumerate(order):
        c = int(codes[s])
        if count[l] == 0:
            first[l], rank[l] = c, r
        count[l] += 1
        if l <= lb:
            lut[c << (lb - l) : (c + 1) << (lb - l)] = (s << 5) | l
    sorted_syms = np.array([s for _, s in order], np.uint16)
    return lut, first, rank, count, sorted_syms, maxl, lb


V4 = ("decode4p", "decode4s", "decode4i", "decode4si", "decode4n")  # kernels v4 candidates (gpu_kernels.py)
V4 += ("decode5_32", "decode5_16", "decode5_32r", "decode5_16r")  # round 2
V4 += ("decode6_32", "decode6_16")  # round 4
V4 += ("decode7_64", "decode7_32", "decode7_16r")  # round 5
STREAM_PAD = 16 + 4 * 34  # zero bytes after a v2+ stream: decode6 copies up to 16 words past a block's position
PER_ITEM = {"decode4i": 2, "decode4si": 2}  # blocks per work-item


SHORT_CODES = 5.0  # mean bits per symbol under which v5 takes decode7_32 at B > 64 (RESULTS section 29)


def decode_kernel(be, B, bits_per_symbol):
    """The decode kernel of the backend's version; v4's candidate from ``be.v4`` (default decode4p); v5, the default
    since 2026-11-04, the fastest decode7 measured for the stream's B and mean code length (RESULTS sections 27, 29)."""
    if be.version == 5:
        if B <= 64:
            return "decode7_16r"
        return "decode7_32" if bits_per_symbol < SHORT_CODES else "decode7_64"
    return {2: "decode2", 3: "decode3"}.get(be.version) or getattr(be, "v4", "decode4p")


def device_stream(be, f, n, lengths, B):
    """Decode one coded stream on the device: returns a device array of n ushort symbols."""
    sizes_n = math.ceil(n / B)
    tail = gp.short_tail(n, B)
    nb_idx = sizes_n - 1 if tail else sizes_n
    form, mn = struct.unpack("<BI", f.read(5))
    wide, form = form & gp.WIDE_FLAG, form & ~gp.WIDE_FLAG
    w, esc = 0, np.zeros(0, np.uint32)
    if form == 0:
        fields = f.read(nb_idx)
        (ne,) = struct.unpack("<I", f.read(4))
        esc = np.frombuffer(f.read(8 * ne), "<u4")
    else:
        (w,) = struct.unpack("<B", f.read(1))
        fields = f.read(math.ceil(nb_idx * w / 8))
    so = np.frombuffer(f.read((8 if wide else 4) * math.ceil(nb_idx / gp.SUPER)), "<u8" if wide else "<u4")
    tail_start = struct.unpack("<Q" if wide else "<I", f.read(8 if wide else 4))[0] if tail else 0
    (nbits,) = struct.unpack("<Q", f.read(8))
    stream = f.read(math.ceil(nbits / 8))
    starts = be.empty(sizes_n, np.uint64)
    be.run(
        "idx_starts",
        nb_idx + tail,
        be.u32(form),
        be.u32(mn),
        be.up(np.frombuffer(fields + PAD, np.uint8)),
        be.u32(w),
        be.up(esc.astype(np.uint32)),
        be.u32(len(esc) // 2),
        be.up(so.astype(np.uint64)),
        be.u64(nb_idx),
        be.u32(int(tail)),
        be.u64(tail_start),
        starts,
    )
    lut, first, rank, count, sorted_syms, maxl, lb = code_tables(lengths)
    out = be.empty(n, np.uint16)
    v2 = (be.version == 2 and B <= MAX_B2) or be.version >= 3
    if v2:  # the stream as little-endian uint32 words of its bytes, padded
        sb = stream + b"\0" * (-len(stream) % 4 + STREAM_PAD)
        stream_buf = be.up(np.frombuffer(sb, "<u4"))
    else:
        stream_buf = be.up(np.frombuffer(stream + PAD, np.uint8))
    name = decode_kernel(be, B, nbits / n) if v2 else "decode"
    be.run(
        name,
        math.ceil(sizes_n / PER_ITEM.get(name, 1)),
        stream_buf,
        starts,
        be.u64(sizes_n),
        be.u32(B),
        be.u64(n),
        be.u32(lb),
        be.up(lut),
        be.u32(maxl),
        be.up(first),
        be.up(rank),
        be.up(count),
        be.up(sorted_syms),
        out,
    )
    return out


def device_field(be, f, kind, name, n, B):
    """One field on the device as n ushort values (TQ2_0 q: its 5-trit groups)."""
    dtype = gp.SPEC[kind][name][1]
    (mode,) = struct.unpack("<B", f.read(1))
    if mode == 2:
        v = np.frombuffer(f.read(np.dtype(dtype).itemsize), np.uint16 if dtype == "<f2" else np.uint8)[0]
        return be.up(np.full(n, v, np.uint16))
    if mode == 0:
        wbits = gp.STORED_BITS[kind][name]
        buf = f.read(math.ceil(n * wbits / 8))
        out = be.empty(n, np.uint16)
        be.run("unpack_fixed", n, be.up(np.frombuffer(buf + PAD, np.uint8)), be.u32(wbits), be.u64(n), out)
        return out
    vals = None
    if dtype == "<f2":
        (A,) = struct.unpack("<I", f.read(4))
        vals = np.frombuffer(f.read(2 * A), "<u2")
    else:
        A = gp.alphabet(kind, name, dtype)
    lengths = gp.read_fixed(f.read(math.ceil(5 * A / 8)), A, 5)
    sym = device_stream(be, f, n, lengths, B if name == "q" else gp.DG)
    if vals is None:
        return sym
    out = be.empty(n, np.uint16)
    be.run("map_values", n, sym, be.up(vals.astype(np.uint16)), be.u64(n), out)
    return out


def device_tensor(be, f, B):
    t, n = struct.unpack("<BQ", f.read(9))
    kind = gp.TYPES[t]
    nblk = n // gp.PER_BLOCK[kind]
    dev = {}
    for name, (per, _dtype) in gp.SPEC[kind].items():
        m = math.ceil(n / gp.GROUP) if (kind == "TQ2_0" and name == "q") else nblk * per
        dev[name] = device_field(be, f, kind, name, m, B)
    kern, names = KIND_FIELDS[kind]
    out = be.empty(nblk * BYTES[kind], np.uint8)
    if be.version >= 2:
        extra = [be.up(DIGITS)] if kind == "TQ2_0" else []
        be.run(
            "repack2" + kern[len("repack") :], nblk * ITEMS2[kind], *[dev[x] for x in names], *extra, be.u64(nblk), out
        )
    else:
        be.run(kern, nblk, *[dev[x] for x in names], be.u64(nblk), out)
    return kind, n, be.down(out, nblk * BYTES[kind], np.uint8).tobytes()


def restore(src, dst, be, check_cpu=False):
    t0 = time.time()
    rows = []
    with open(src, "rb") as f, open(dst, "wb") as o:
        if f.read(4) != gp.MAGIC:
            sys.exit("not a GQZ2 file")
        size, _off, B, hl = struct.unpack("<QQHI", f.read(22))
        o.write(zstd.decompress(f.read(hl)))
        (nc,) = struct.unpack("<I", f.read(4))
        for _ in range(nc):
            (kind,) = struct.unpack("<B", f.read(1))
            if kind == 0:
                (n,) = struct.unpack("<Q", f.read(8))
                o.write(f.read(n))
                continue
            p0 = f.tell()
            k0 = be.kernel_s
            kt, n, data = device_tensor(be, f, B)
            r = {"type": kt, "weights": n, "kernel_s": be.kernel_s - k0}
            if check_cpu:
                p1 = f.tell()
                f.seek(p0)
                r["equal_to_cpu"] = gp.decode_tensor(f, B) == data
                assert f.tell() == p1
            rows.append(r)
            o.write(data)
        if o.tell() != size:
            sys.exit(f"restored {o.tell()} bytes, expected {size}")
    return {
        "backend": be.name,
        "kernels": be.version,
        "file": src,
        "bytes": size,
        "tensors": len(rows),
        "kernel_s": be.kernel_s,
        "per_kernel_s": dict(be.per_kernel),
        "kernel_attributes": dict(getattr(be, "attrs", {})),
        "wall_s": time.time() - t0,
        "rows": rows,
    }


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--backend", choices=("opencl", "cupy"), default="opencl")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--check-cpu", action="store_true")
    ap.add_argument(
        "--kernels",
        type=int,
        choices=(1, 2, 3, 4, 5),
        default=5,
        help="kernel version (v2: RESULTS section 15; v3: section 16; v4: candidates, --v4; v5: decode7 chosen by B and code length, sections 27, 29)",
    )
    ap.add_argument("--v4", choices=V4, default="decode4p", help="the v4 decode kernel")
    ap.add_argument("--json")
    return ap


def default_kernels():
    return parser().get_default("kernels")


def main():
    a = parser().parse_args()
    be = OpenCL(a.device, a.kernels) if a.backend == "opencl" else Cupy(a.device, a.kernels)
    be.v4 = a.v4
    r = restore(a.src, a.dst, be, a.check_cpu)
    summary = {k: v for k, v in r.items() if k != "rows"}
    if a.check_cpu:
        summary["all_equal_to_cpu"] = all(x["equal_to_cpu"] for x in r["rows"])
    print(json.dumps(summary, indent=1))
    if a.json:
        with open(a.json, "w") as fj:
            json.dump(r | summary, fj, indent=1)
    if a.check_cpu and not summary["all_equal_to_cpu"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
