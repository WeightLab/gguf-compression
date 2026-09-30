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
    ("Q4_K: scale high bits shifted wrong", "(s[:, 0:4] >> 6) << 4", "(s[:, 0:4] >> 6) << 3"),
    ("Q6_K: scales on wrong sub-blocks", "np.repeat(s, 16, axis=1)", "np.repeat(s, 16, axis=1)[:, ::-1]"),
    (
        "Q4_K: mins dropped in dequant",
        'return (s * f["q"].astype(np.float32) - m)',
        'return (s * f["q"].astype(np.float32))',
    ),
]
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
