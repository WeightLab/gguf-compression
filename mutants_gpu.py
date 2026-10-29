"""Shows that test_gpu_decode.py can fail: runs it on copies of gpu_kernels.py, each with one deliberate bug
in a kernel. Every mutant must make a test fail; a collection error (exit code 2 or more) does not count.

    .venv/bin/python mutants_gpu.py
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MUTANTS = [
    ("idx_starts: superblock offset ignored", "ulong s = so[sb];", "ulong s = 0;"),
    (
        "idx_starts: escape search off by one",
        "if ((ulong)esc[2 * mid] < j) lo = mid + 1;",
        "if ((ulong)esc[2 * mid] <= j) lo = mid + 1;",
    ),
    ("idx_starts: short last block start", "starts[b] = tail; return;", "starts[b] = tail + 1; return;"),
    ("peek: window one bit late", "(40 - (uint)(pos & 7) - L)", "(39 - (uint)(pos & 7) - L)"),
    (
        "decode: canonical search skips a length",
        "for (l = lut_bits + 1; l <= maxl; l++)",
        "for (l = lut_bits + 2; l <= maxl; l++)",
    ),
    (
        "unpack_fixed: one bit late",
        "out[i] = (ushort)peek(buf, i * w, w);",
        "out[i] = (ushort)peek(buf, i * w + 1, w);",
    ),
    ("map_values: ranks not mapped", "out[i] = vals[idx[i]];", "out[i] = idx[i];"),
    (
        "repack_q8_0: sign bit not restored",
        "o[2 + i] = (uchar)(q[k * 32 + i] ^ 0x80);",
        "o[2 + i] = (uchar)(q[k * 32 + i]);",
    ),
    ("repack_q6_k: qh bits of q1 misplaced", "((q1 >> 4) << 2)", "((q1 >> 4) << 3)"),
    (
        "scales_mins_k4: high scale bits",
        "o[i] = (uchar)((sc[i] & 63) | ((sc[4 + i] >> 4) << 6));",
        "o[i] = (uchar)((sc[i] & 63) | ((sc[4 + i] >> 3) << 6));",
    ),
    ("repack_q5_k: fifth bit of hi on the wrong qh bit", "((hi >> 4) << (2 * c + 1))", "((hi >> 4) << (2 * c))"),
    ("repack_iq4_xs: scale high bits", "sh |= (uint)(sc[ib] >> 4) << (2 * ib);", "sh |= (uint)(sc[ib] >> 4) << ib;"),
    (
        "repack_tq2_0: wrong trit of the group",
        "for (uint r = (uint)(g % 5); r; r--) v /= 3;",
        "for (uint r = (uint)(g % 5) + 1; r; r--) v /= 3;",
    ),
    (
        "repack_*: FP16 bytes swapped",
        "o[0] = (uchar)(v & 255); o[1] = (uchar)(v >> 8);",
        "o[1] = (uchar)(v & 255); o[0] = (uchar)(v >> 8);",
    ),
]
src = (HERE / "gpu_kernels.py").read_text()
missed = 0
for name, old, new in MUTANTS:
    if src.count(old) != 1:
        sys.exit(f"pattern not found once for mutant {name!r}")
    with tempfile.TemporaryDirectory() as d:
        for f in HERE.glob("*.py"):
            shutil.copy(f, d)
        pathlib.Path(d, "gpu_kernels.py").write_text(src.replace(old, new, 1))
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_gpu_decode.py"],
            cwd=d,
            capture_output=True,
            text=True,
            check=False,
        )
    caught = r.returncode == 1
    missed += not caught
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    print(f"mutant [{name}]: exit {r.returncode}, {'caught' if caught else 'MISSED'} ({last})", flush=True)
sys.exit(1 if missed else 0)
