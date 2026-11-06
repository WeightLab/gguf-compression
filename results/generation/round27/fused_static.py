"""Registers, code bytes and stack accesses of the fused kernels in groups of 16, on sm_61, from one library.

python3 fused_static.py lib.so
"""

import glob
import os
import re
import subprocess
import sys
import tempfile

CU = os.path.expanduser("~/cuda-12.6/bin/cuobjdump")
NAMES = ("fused_mmvf_idx8_v3g16", "fused_mmvf_idx8_f16")


def main():
    lib = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(
            [CU, "-xelf", "all", lib],
            cwd=d,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        for f in sorted(glob.glob(d + "/*.sm_61.cubin")):
            with open(f, "rb") as h:
                if b"fused_mmvf_idx8_v3g16" not in h.read():
                    continue
            secs = subprocess.run(
                ["readelf", "-S", "-W", f],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                check=False,
            ).stdout
            for name in NAMES:
                m = re.search(
                    r"\.text\."
                    + name
                    + r"\s+\S+\s+\S+\s+\S+\s+([0-9a-f]+)\s+\S+\s+\S*\s*\d+\s+(\d+)\s+\d+",
                    secs,
                )
                sass = subprocess.run(
                    [CU, "-sass", "-fun", name, f],
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    check=False,
                ).stdout
                stack = len(re.findall(r"\b(?:LDL|STL)\b", sass))
                if m:
                    print(
                        f"{name}: registers {int(m[2]) >> 24}, code {int(m[1], 16)} bytes, stack accesses {stack}"
                    )
                else:
                    print(f"{name}: not found")


if __name__ == "__main__":
    main()
