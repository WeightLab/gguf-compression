"""Compiles each OpenCL kernel of ggml-opencl with Intel's driver and lists those that fail, with their first error.

    python cl_compile_all.py kernels_dir "build options"
"""

import glob
import os
import re
import sys

import pyopencl as cl


def main():
    plat = [p for p in cl.get_platforms() if "Intel" in p.name][0]
    dev = plat.get_devices()[0]
    ctx = cl.Context([dev])
    print(plat.name, "|", dev.name, "|", dev.driver_version, "| options:", sys.argv[2])
    ok, bad = 0, []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.cl"))):
        with open(f) as h:
            src = h.read()
        try:
            cl.Program(ctx, src).build(options=sys.argv[2])
            ok += 1
        except cl.Error as e:
            errs = re.findall(r"^.*error:.*$", str(e), re.M)
            bad.append((os.path.basename(f), len(errs), errs[0][:150] if errs else str(e)[:150]))
    print(f"compiled {ok}, failed {len(bad)}")
    for b in bad:
        print(b)


if __name__ == "__main__":
    main()
