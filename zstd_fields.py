"""A format-aware zstd baseline (PREDICTIONS.md, 2026-10-29): the quantized tensors split into kquants.py's
fields, each field compressed with the zstd command line, so zstd gets the same field separation as the
container of section 10 but codes it its own way.

- Z1: one stream per (type, field), the field of every tensor of that type concatenated in file order;
- Z2: one stream per (tensor, field).
q and the 6- and 8-bit fields as one byte per value, FP16 fields as two; TQ2_0's q as 5-trit groups (one
byte each). The header (bytes before the data offset) is compressed at the same level; F32 tensors and
padding are counted raw. Each stream costs its compressed bytes plus 8 bytes for its length. No random
access inside a stream.

    python zstd_fields.py FILE.gguf --levels 3 19 --out results/zstd_fields/X.json
"""

import argparse
import json
import os
import subprocess
import threading
import time

import numpy as np

import gguf_read
import kquants
from gguf_pack import SPEC
from kq_measure import trit_groups

LENGTH_BYTES = 8


class Zstd:
    """A zstd process fed through a pipe; counts its output bytes."""

    def __init__(self, level):
        self.p = subprocess.Popen(
            ["zstd", "-T0", f"-{level}", "-c", "-q"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.out = 0
        self.t = threading.Thread(target=self._drain)
        self.t.start()

    def _drain(self):
        while chunk := self.p.stdout.read(1 << 20):
            self.out += len(chunk)

    def write(self, b):
        self.p.stdin.write(b)

    def close(self):
        self.p.stdin.close()
        self.t.join()
        if self.p.wait() != 0:
            raise RuntimeError("zstd failed")
        return self.out


def field_bytes(kind, name, fields):
    v = fields[name]
    if kind == "TQ2_0" and name == "q":
        v, _ = trit_groups(v.reshape(-1))
    return np.ascontiguousarray(v).reshape(-1).view(np.uint8).tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 19])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    g = gguf_read.read(a.gguf)
    size = os.path.getsize(a.gguf)
    off = g["data_start"]
    qt = [t for t in sorted(g["tensors"], key=lambda t: t["abs_offset"]) if t["type_name"] in SPEC]
    raw_rest = size - off - sum(t["nbytes"] for t in qt)  # F32 tensors and padding
    with open(a.gguf, "rb") as f:
        header = f.read(off)
    res = {"file": os.path.basename(a.gguf), "original_bytes": size, "header_bytes": off, "raw_rest_bytes": raw_rest}
    res["zstd_version"] = subprocess.run(
        ["zstd", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    for lvl in a.levels:
        z = Zstd(lvl)
        z.write(header)
        hz = z.close()
        # Z1: per (type, field), tensors concatenated; one zstd process at a time (bounded memory)
        z1 = {}
        for kind in sorted({t["type_name"] for t in qt}):
            for name in SPEC[kind]:
                z = Zstd(lvl)
                n_in = 0
                for t in qt:
                    if t["type_name"] != kind:
                        continue
                    _raw, fields = kquants.read_tensor(a.gguf, t)
                    b = field_bytes(kind, name, fields)
                    n_in += len(b)
                    z.write(b)
                    del fields, b, _raw
                z1[f"{kind}.{name}"] = {"in": n_in, "out": z.close()}
                print(f"-{lvl} Z1 {kind}.{name}: {n_in} -> {z1[f'{kind}.{name}']['out']}", flush=True)
        # Z2: per (tensor, field)
        z2_out, z2_streams = 0, 0
        for t in qt:
            _raw, fields = kquants.read_tensor(a.gguf, t)
            for name in SPEC[t["type_name"]]:
                z = Zstd(lvl)
                z.write(field_bytes(t["type_name"], name, fields))
                z2_out += z.close()
                z2_streams += 1
            del fields, _raw
        z1_total = hz + raw_rest + sum(v["out"] + LENGTH_BYTES for v in z1.values())
        z2_total = hz + raw_rest + z2_out + LENGTH_BYTES * z2_streams
        res[f"level{lvl}"] = {
            "header_out": hz,
            "Z1_streams": z1,
            "Z1_bytes": z1_total,
            "Z1_fraction": z1_total / size,
            "Z2_streams": z2_streams,
            "Z2_stream_bytes": z2_out,
            "Z2_bytes": z2_total,
            "Z2_fraction": z2_total / size,
        }
        print(
            f"-{lvl}: Z1 {z1_total} = {100 * z1_total / size:.4f}%, Z2 {z2_total} = {100 * z2_total / size:.4f}%",
            flush=True,
        )
    res["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as fj:
        json.dump(res, fj, indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("level")}, indent=1))


if __name__ == "__main__":
    main()
