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
    ("metadata always raw", "if coded >= raw_bits:", "if True:"),
    (
        "block size stored in one byte (the bug of the first B = 256 run)",
        'struct.pack("<QQHI", size, off, B, len(hdr))',
        'struct.pack("<QQBI", size, off, B, len(hdr))',
    ),
    (
        "fixed-width fields read LSB first",
        "weights = 1 << np.arange(w - 1, -1, -1, dtype=np.int64)",
        "weights = 1 << np.arange(w, dtype=np.int64)",
    ),
    (
        "5-trit groups unpacked in the wrong digit order",
        "digits = (g[:, None] // (3 ** np.arange(GROUP, dtype=np.uint16))) % 3",
        "digits = (g[:, None] // (3 ** np.arange(GROUP - 1, -1, -1, dtype=np.uint16))) % 3",
    ),
    (
        "short last block kept in the index fields (the bug of the first TQ2_0 run)",
        "    return n > B and n % B != 0",
        "    return False",
    ),
    (
        "constant field decoded as zeros",
        "return np.full(n, np.frombuffer(f.read(np.dtype(dtype).itemsize), dtype)[0])",
        "return np.zeros(n, dtype) + 0 * len(f.read(np.dtype(dtype).itemsize))",
    ),
    # wide streams (u64 offsets, 2026-10-31)
    (
        "wide flag ignored when reading the index",
        "wide, form = form & WIDE_FLAG, form & ~WIDE_FLAG",
        "wide, form = 0, form & ~WIDE_FLAG",
    ),
    (
        "wide offsets written as u32",
        'f.write(so.astype("<u8" if wide else "<u4").tobytes())',
        'f.write(so.astype("<u4").tobytes())',
    ),
    (
        "short block start read as u32 in a wide stream",
        'starts = np.append(starts, struct.unpack("<Q" if wide else "<I", f.read(8 if wide else 4))[0])',
        'starts = np.append(starts, struct.unpack("<I", f.read(4))[0])',
    ),
    ("wide from one bit later", "return int(bb[:-1].sum()) >= WIDE", "return int(bb[:-1].sum()) > WIDE"),
    # F16 and BF16 (2026-11-04)
    ("encoding step not capped", "return max(1, min(CHUNK, MAX_STEP // B)) * B", "return CHUNK * B"),
    (
        "encoding step not whole blocks",
        "return max(1, min(CHUNK, MAX_STEP // B)) * B",
        "return max(1, min(CHUNK, MAX_STEP // B)) * B + 1",
    ),
    ("small 16-bit tensors not kept raw", 'if t["type_name"] in SIXTEEN and f.tell() - p0 >= 9 + n:', "if False:"),
    (
        "raw fallback leaves the coded bytes behind",
        "                f.seek(p0)\n                f.truncate()\n",
        "",
    ),
    (
        "m read with the 6-bit alphabet",
        'return 256 if dtype == "i1" or name == "m" else 64',
        'return 256 if dtype == "i1" else 64',
    ),
    (
        "8-bit raw read skips one byte",
        "return np.frombuffer(f.read(n), np.uint8).view(dtype)",
        "return np.frombuffer(f.read(n) + b'x', np.uint8)[1:].view(dtype)",
    ),
    (
        "8-bit raw write truncated to 7 bits",
        "return np.asarray(values).astype(np.uint8).tobytes()",
        "return (np.asarray(values).astype(np.uint8) & 127).tobytes()",
    ),
]
src = (HERE / "gguf_pack.py").read_text()
missed = 0
for name, old, new in MUTANTS:
    if src.count(old) != 1:
        sys.exit(f"pattern not found once for mutant {name!r}")
    with tempfile.TemporaryDirectory() as d:
        for f in ("test_gguf_pack.py", "gguf_read.py", "q8_measure.py", "kquants.py", "kq_measure.py"):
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
