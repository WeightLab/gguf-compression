"""Compiles gpu_kernels.SRC with NVRTC (CUDA dialect) for the given architectures, without a GPU, and lists
the kernels found in the PTX. Exit status 1 if a compile fails.

    python gpu_compile_check.py --nvrtc LIB [--sm 61 80 90]
"""

import argparse
import ctypes
import re
import sys

from gpu_kernels import SRC


def nvrtc_ptx(lib, sm):
    prog = ctypes.c_void_p()
    assert lib.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"gqz.cu", 0, None, None) == 0
    opts = [f"--gpu-architecture=compute_{sm}".encode()]
    rc = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value + 1)
    lib.nvrtcGetProgramLog(prog, log)
    ptx = ""
    if rc == 0:
        lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetPTX(prog, buf)
        ptx = buf.value.decode()
    return rc, log.value.decode(errors="replace"), ptx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvrtc", required=True)
    ap.add_argument("--sm", nargs="+", default=["61", "80"])
    a = ap.parse_args()
    lib = ctypes.CDLL(a.nvrtc)
    v = (ctypes.c_int(), ctypes.c_int())
    lib.nvrtcVersion(ctypes.byref(v[0]), ctypes.byref(v[1]))
    print(f"NVRTC {v[0].value}.{v[1].value}")
    bad = 0
    for sm in a.sm:
        rc, log, ptx = nvrtc_ptx(lib, sm)
        kernels = sorted(set(re.findall(r"\.entry\s+(\w+)", ptx)))
        print(f"sm_{sm}: {'OK' if rc == 0 else 'FAILED'}; {len(kernels)} kernels: {' '.join(kernels)}")
        if log.strip():
            print(log.strip())
        bad += rc != 0
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
