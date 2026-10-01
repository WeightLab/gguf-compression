"""Shows that kquants_check.py can fail: runs it on copies of kquants.py, each with one
deliberate bug, and prints how many tensors it flags. Every mutant must be flagged by a
MISMATCH line; an exit code alone (a crash) does not count.

    python mutants_kquants.py FILE.gguf
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MUTANTS = [
    ("Q4_K: low nibble read as high", "q[:, 64 * c : 64 * c + 32] = b & 0xF", "q[:, 64 * c : 64 * c + 32] = b >> 4"),
    ("Q6_K: wrong ql half", "q[:, o + 32 : o + 64] = (b & 0xF)", "q[:, o + 32 : o + 64] = (a & 0xF)"),
    ("Q4_K/Q5_K: scale high bits shifted wrong", "(s[:, 0:4] >> 6) << 4", "(s[:, 0:4] >> 6) << 3"),
    ("Q6_K: scales on wrong sub-blocks", "np.repeat(s, 16, axis=1)", "np.repeat(s, 16, axis=1)[:, ::-1]"),
    (
        "Q4_K: mins dropped in dequant",
        'return (s * f["q"].astype(np.float32) - m)',
        'return (s * f["q"].astype(np.float32))',
    ),
    ("Q5_K: fifth bit from the wrong qh bit", "(((qh >> (2 * c)) & 1) << 4)", "(((qh >> (2 * c + 1)) & 1) << 4)"),
    (
        "IQ4_XS: scale offset 31 instead of 32",
        '(f["scales"].astype(np.float32) - 32)',
        '(f["scales"].astype(np.float32) - 31)',
    ),
    ("IQ4_XS: one level of the table wrong", "38, 53, 69", "38, 54, 69"),
    (
        "IQ4_XS: scale high bits from the wrong pair",
        "(((sh >> (2 * ib)) & 3) << 4)",
        "(((sh >> (2 * (ib ^ 1))) & 3) << 4)",
    ),
    ("Q8_0: offset 127 instead of 128", '(f["q"].astype(np.float32) - 128)', '(f["q"].astype(np.float32) - 127)'),
    (
        "TQ2_0: weight order within a byte wrong",
        "q[:, 128 * j + 32 * k : 128 * j + 32 * k + 32] = (b >> (2 * k)) & 3",
        "q[:, 128 * j + 32 * k : 128 * j + 32 * k + 32] = (b >> (2 * (3 - k))) & 3",
    ),
    (
        "TQ2_0: zero code 0 instead of 1",
        '(f["q"].astype(np.float32) - 1)).reshape(-1)\n    if kind == "IQ4_XS"',
        '(f["q"].astype(np.float32) - 0)).reshape(-1)\n    if kind == "IQ4_XS"',
    ),
]
if len(sys.argv) < 2:
    sys.exit("usage: python mutants_kquants.py FILE.gguf [FILE.gguf ...]")
src = (HERE / "kquants.py").read_text()
missed = 0
for name, old, new in MUTANTS:
    if old not in src:
        sys.exit(f"pattern not found for mutant {name!r}")
    with tempfile.TemporaryDirectory() as d:
        for f in ("kquants_check.py", "gguf_read.py"):
            shutil.copy(HERE / f, d)
        pathlib.Path(d, "kquants.py").write_text(src.replace(old, new, 1))
        r = subprocess.run(
            [sys.executable, "kquants_check.py", *(str(pathlib.Path(x).resolve()) for x in sys.argv[1:])],
            cwd=d,
            capture_output=True,
            text=True,
            check=False,
        )
    flagged = r.stdout.count("MISMATCH")
    missed += flagged == 0  # a crash is not a detection
    print(f"mutant [{name}]: exit {r.returncode}, {flagged} tensors flagged")
sys.exit(1 if missed else 0)
