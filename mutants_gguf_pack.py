"""Shows that test_gguf_pack.py can fail: runs it on copies of gguf_pack.py, each with one deliberate
bug. Every mutant must make a test fail; a collection error (exit code 2 or more) does not count.

    python mutants_gguf_pack.py
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MUTANTS = [
    (
        "superblock offsets ignored (global cumsum)",
        "return so[np.arange(nb) // SUPER] + cs - cs[(np.arange(nb) // SUPER) * SUPER]",
        "return cs",
    ),
    ("escapes not applied", "lens[esc[:, 0]] = esc[:, 1]", "pass"),
    ("short last block not handled", "s[-1] = n - B * (nb - 1)", "s[-1] = B"),
    (
        "window shifted by one bit",
        "win = (w >> (32 - maxl - (p & 7)).astype(np.uint32)) & mask",
        "win = (w >> (31 - maxl - (p & 7)).astype(np.uint32)) & mask",
    ),
    ("d always raw", "if model >= 16 * len(dv):", "if True:"),
    (
        "block size stored in one byte (the bug of the first B = 256 run)",
        'struct.pack("<QQHI", size, off, B, len(hdr))',
        'struct.pack("<QQBI", size, off, B, len(hdr))',
    ),
    (
        "fixed-width fields read LSB first",
        "(1 << np.arange(w - 1, -1, -1, dtype=np.int64))",
        "(1 << np.arange(w, dtype=np.int64))",
    ),
]
src = (HERE / "gguf_pack.py").read_text()
missed = 0
for name, old, new in MUTANTS:
    if src.count(old) != 1:
        sys.exit(f"pattern not found once for mutant {name!r}")
    with tempfile.TemporaryDirectory() as d:
        for f in ("test_gguf_pack.py", "gguf_read.py", "q8_measure.py"):
            shutil.copy(HERE / f, d)
        pathlib.Path(d, "gguf_pack.py").write_text(src.replace(old, new, 1))
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_gguf_pack.py"],
            cwd=d,
            capture_output=True,
            text=True,
            check=False,
        )
    caught = r.returncode == 1
    missed += not caught
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    print(f"mutant [{name}]: exit {r.returncode}, {'caught' if caught else 'MISSED'} ({last})")
sys.exit(1 if missed else 0)
