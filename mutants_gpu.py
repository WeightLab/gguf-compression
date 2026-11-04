"""Shows that test_gpu_decode.py can fail: runs it on copies of gpu_kernels.py (or, where a mutant names it,
gpu_decode.py), each with one deliberate bug. Every mutant must make a test fail; a collection error (exit code 2 or more) does not count.

    .venv/bin/python mutants_gpu.py
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MUTANTS = [
    # v5: the kernel chosen by B and code length (2026-11-04); mutants in gpu_decode.py
    (
        "v5: B rule off",
        'if B <= 64:\n            return "decode7_16r"',
        'if B <= 32:\n            return "decode7_16r"',
        "gpu_decode.py",
    ),
    (
        "v5: code length ignored",
        'return "decode7_32" if bits_per_symbol < SHORT_CODES else "decode7_64"',
        'return "decode7_64"',
        "gpu_decode.py",
    ),
    # F16 and BF16 (2026-11-04)
    ("f16_value: sign not restored", "return ((m >> 7) << 15) | ((q >> 3) << 10)", "return ((q >> 3) << 10)"),
    ("f16_value: low bits lost", "((m & 0x7F) << 3) | (q & 7); }", "((m & 0x7F) << 3); }"),
    ("bf16_value: exponent one bit off", "(q << 7) | (m & 0x7F); }", "(q << 6) | (m & 0x7F); }"),
    # v1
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
        "            for (l = lut_bits + 1; l <= maxl; l++) {\n                uint c = peek(",
        "            for (l = lut_bits + 2; l <= maxl; l++) {\n                uint c = peek(",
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
    (
        "repack_q6_k: qh bits of q1 misplaced",
        "            o[128 + 32 * h + i] = (uchar)((q0 >> 4) | ((q1 >> 4) << 2)",
        "            o[128 + 32 * h + i] = (uchar)((q0 >> 4) | ((q1 >> 4) << 3)",
    ),
    (
        "scales_mins_k4: high scale bits",
        "o[i] = (uchar)((sc[i] & 63) | ((sc[4 + i] >> 4) << 6));",
        "o[i] = (uchar)((sc[i] & 63) | ((sc[4 + i] >> 3) << 6));",
    ),
    (
        "repack_q5_k: fifth bit of hi on the wrong qh bit",
        "            h |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c + 1));",
        "            h |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c));",
    ),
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
    # v2
    (
        "decode2: start offset in the word off by one",
        "uint skip = (uint)(pos & 31);\n        buf <<= skip;\n        uint avail",
        "uint skip = (uint)(pos & 31) + 1;\n        buf <<= skip;\n        uint avail",
    ),
    ("decode2: refill too late for long codes", "\n            if (avail < 32) {", "\n            if (avail < 8) {"),
    (
        "decode2: words not byte-swapped",
        "DEV uint bswap32(uint x) { return",
        "DEV uint bswap32(uint x) { return x; return",
    ),
    (
        "decode2: canonical code read one bit short",
        "uint c = (uint)(buf >> (64 - l));",
        "uint c = (uint)(buf >> (65 - l));",
    ),
    ("decode2: no barrier before the staged write", "    BARRIER();\n    ulong base", "    ulong base"),
    ("decode2: staged write misplaced", "out[base + i] = tile[i];", "out[base + i] = tile[i ^ 1];"),
    ("repack2_q8_0: sign bit not restored", "o[2 + i] = (uchar)(q[g] ^ 0x80);", "o[2 + i] = (uchar)(q[g]);"),
    (
        "repack2_q6_k: qh bits of q1 misplaced",
        "\n    o[128 + 32 * h + i] = (uchar)((q0 >> 4) | ((q1 >> 4) << 2)",
        "\n    o[128 + 32 * h + i] = (uchar)((q0 >> 4) | ((q1 >> 4) << 3)",
    ),
    (
        "repack2_q5_k: fifth bit of hi on the wrong qh bit",
        "\n        h |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c + 1));",
        "\n        h |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c));",
    ),
    # v3
    ("decode3: chunk written to the wrong place", "uint kk = c * CH + i % CH;", "uint kk = c * CH + (i + 1) % CH;"),
    ("decode3: no barrier after the chunk write", "        BARRIER();\n    }\n}", "    }\n}"),
    (
        "decode3: refill too late for long codes",
        "                if (avail < 32) {\n                    buf |= (ulong)bswap32(words[w]) << (32 - avail);\n                    avail += 32;\n                    w++;\n                }\n                uint t = lut[(uint)(buf >> (64 - lut_bits))];\n                uint l = t & 31u, sym;\n                if (l) {\n                    sym = t >> 5;\n                } else {\n                    sym = 0xFFFFu;\n                    for (l = lut_bits + 1; l <= maxl; l++) {\n                        uint cc",
        "                if (avail < 8) {\n                    buf |= (ulong)bswap32(words[w]) << (32 - avail);\n                    avail += 32;\n                    w++;\n                }\n                uint t = lut[(uint)(buf >> (64 - lut_bits))];\n                uint l = t & 31u, sym;\n                if (l) {\n                    sym = t >> 5;\n                } else {\n                    sym = 0xFFFFu;\n                    for (l = lut_bits + 1; l <= maxl; l++) {\n                        uint cc",
    ),
    ("decode3: chunk count one short", "uint nch = (B + CH - 1) / CH;", "uint nch = B / CH;"),
    # ("repack2_iq4_xs: header written by every position", "if (ib == 0 && i == 0)" -> "if (i == 0)") was tried
    # on 2026-10-30 and survived: every writer stores the same bytes, so it is an equivalent mutant, replaced by:
    (
        "repack2_iq4_xs: scale high bits",
        "for (int j = 0; j < 8; j++) sh |= (uint)(sc[j] >> 4) << (2 * j);",
        "for (int j = 0; j < 8; j++) sh |= (uint)(sc[j] >> 4) << j;",
    ),
    (
        "repack2_tq2_0: wrong digit of the group",
        "v |= (uint)digits[5 * (uint)groups[w / 5] + (uint)(w % 5)] << (2 * l);",
        "v |= (uint)digits[5 * (uint)groups[w / 5] + (uint)((w + 1) % 5)] << (2 * l);",
    ),
    # v4 candidates (2026-11-04)
    ("v4: tile read back without the padding", "tile[(i / CH) * TS + i % CH]", "tile[(i / CH) * CH + i % CH]"),
    (
        "v4: refill too late for long codes",
        "    if (avail < 32) {                                            \\",
        "    if (avail < 8) {                                             \\",
    ),
    (
        "decode4p: symbol written one place late",
        "DECODE_ONE(lut, buf, avail, sym)\n                tile[LID * TS + k] = (ushort)sym;",
        "DECODE_ONE(lut, buf, avail, sym)\n                tile[LID * TS + k + 1] = (ushort)sym;",
    ),
    (
        "decode4s: half of the window table copied",
        "for (uint i = LID; i < (1u << lut_bits); i += WG) slut[i] = lut[i];\n    BARRIER();\n    ulong b0",
        "for (uint i = LID; i < (1u << (lut_bits - 1)); i += WG) slut[i] = lut[i];\n    BARRIER();\n    ulong b0",
    ),
    (
        "decode4si: no barrier after the table copy",
        "slut[i] = lut[i];\n    BARRIER();\n    DECODE_PAIR(slut)",
        "slut[i] = lut[i];\n    DECODE_PAIR(slut)",
    ),
    ("decode4i: second block one late", "bb2 = ba + WG;", "bb2 = ba + WG + 1;"),
    (
        "decode4i: second block written over the first",
        "tile[(WG + LID) * TS + k] = (ushort)s1;",
        "tile[LID * TS + k] = (ushort)s1;",
    ),
    ("decode4i: only the first half written out", "WRITE_CHUNK(2 * WG)", "WRITE_CHUNK(WG)"),
    (
        "decode4n: last symbol of a block not written",
        "for (; o < e; o++) {\n        uint sym;",
        "for (; o + 1 < e; o++) {\n        uint sym;",
    ),
    # v4 round 2 (2026-11-04)
    (
        "decode5: chunk written to the wrong place",
        "uint kk = c * CHV + i % CHV;",
        "uint kk = c * CHV + (i + 1) % CHV;",
    ),
    ("decode5: chunk count one short", "uint nck = (B + CHV - 1) / CHV;", "uint nck = B / CHV;"),
    # v4 round 4 (2026-11-04)
    (
        "decode6: staged word of the wrong place in its block",
        "inw[blk * (KV + 1) + j] = words[wpos[blk] + j];",
        "inw[blk * (KV + 1) + j] = words[wpos[blk] + j + 1];",
    ),
    (
        "decode6: staged words used one past those copied",
        "uint x = jj < KV ? inw[LID * (KV + 1) + (uint)jj] : words[w];",
        "uint x = jj <= KV ? inw[LID * (KV + 1) + (uint)jj] : words[w];",
    ),
    # v4 round 5 (2026-11-04)
    (
        "decode7: the prefetched word not advanced",
        "                        w++;                                                                                 \\\n                        nxt = words[w];",
        "                        nxt = words[w];                                                                      \\\n                        w++;",
    ),
    # wide streams (u64 offsets, 2026-10-31)
    ("idx_starts: superblock offset cut to 32 bits", "ulong s = so[sb];", "ulong s = (uint)so[sb];"),
    ("idx_starts: short block start cut to 32 bits", "starts[b] = tail; return;", "starts[b] = (uint)tail; return;"),
    (
        "device_stream: wide flag ignored",
        "wide, form = form & gp.WIDE_FLAG, form & ~gp.WIDE_FLAG",
        "wide, form = 0, form & ~gp.WIDE_FLAG",
        "gpu_decode.py",
    ),
    (
        "device_stream: short block start read as u32 in a wide stream",
        'tail_start = struct.unpack("<Q" if wide else "<I", f.read(8 if wide else 4))[0] if tail else 0',
        'tail_start = struct.unpack("<I", f.read(4))[0] if tail else 0',
        "gpu_decode.py",
    ),
]
missed = 0
for name, old, new, *target in MUTANTS:
    target = target[0] if target else "gpu_kernels.py"
    src = (HERE / target).read_text()
    if src.count(old) != 1:
        sys.exit(f"pattern not found once for mutant {name!r}")
    with tempfile.TemporaryDirectory() as d:
        for f in HERE.glob("*.py"):
            shutil.copy(f, d)
        pathlib.Path(d, target).write_text(src.replace(old, new, 1))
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
