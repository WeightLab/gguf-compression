"""Shows that test_ternary_split.py can fail: runs it on copies of ternary_split.py, each with
one deliberate bug (the six of the 2026-10-28 review, which found five surviving). Every mutant
must make a test fail; a collection error (exit code 2 or more) does not count.

    python mutants_ternary.py
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MUTANTS = [
    ("Huffman table bits removed", "int((c * lengths).sum()) + 5 * 256", "int((c * lengths).sum())"),
    (
        "split offsets dropped from coded_both",
        'bits += r["split1024_bits"] - r["raw_bits"]',
        "bits += 0",
    ),
    ("raw when smaller removed", 'bits += min(coded, 8 * r[f"{name}_bytes"])', "bits += coded"),
    ("mask/sign byte entropy set to 0", "entropy(c) * packed.size,", "0.0,"),
    (
        "trit entropy replaced by the mask entropy",
        'n * (hb(p0) + (1 - p0) * hb(r["plus"] / signs.size))',
        "n * hb(p0)",
    ),
    ("superblock offsets dropped", "return nb * w + math.ceil(nb / SUPER) * 32, w", "return nb * w, w"),
]
src = (HERE / "ternary_split.py").read_text()
missed = 0
for name, old, new in MUTANTS:
    if src.count(old) != 1:
        sys.exit(f"pattern not found once for mutant {name!r}")
    with tempfile.TemporaryDirectory() as d:
        for f in ("test_ternary_split.py", "gguf_read.py", "kquants.py", "kq_measure.py", "q8_measure.py"):
            shutil.copy(HERE / f, d)
        pathlib.Path(d, "ternary_split.py").write_text(src.replace(old, new, 1))
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_ternary_split.py"],
            cwd=d,
            capture_output=True,
            text=True,
            check=False,
        )
    caught = r.returncode == 1  # 1 = some test failed; 2+ = interrupted or collection error
    missed += not caught
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    print(f"mutant [{name}]: exit {r.returncode}, {'caught' if caught else 'MISSED'} ({last})")
sys.exit(1 if missed else 0)
