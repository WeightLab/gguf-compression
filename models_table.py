"""Tables of the other-models session (RESULTS.md section 18, PREDICTIONS M1-M6) from its raw files:
container size against zstd, and the GPU decoder (kernels v3) per file.

    python models_table.py results/models_session > results/models_session/table.txt
"""

import glob
import json
import os
import pathlib
import re
import statistics
import sys


def text(p):
    return pathlib.Path(p).read_text()


def load(p):
    return json.loads(text(p))


d = sys.argv[1]
R = f"{d}/results"
FILES = [os.path.basename(p)[5:-10] for p in sorted(glob.glob(f"{R}/container/pack_*_B256.json"))]
FILES += sorted({os.path.basename(p)[5:-10] for p in glob.glob(f"{d}/wide/container/pack_*_B256.json")} - set(FILES))


def pack(stem, B):
    for base in (f"{R}/container", f"{d}/wide/container"):
        p = f"{base}/pack_{stem}_B{B}.json"
        if os.path.exists(p):
            return load(p)["summary"]
    return None


def cmp_ok(stem, B):
    for base in (f"{d}/wide/container", f"{R}/container"):
        p = f"{base}/run_{stem}_B{B}.log"
        if os.path.exists(p) and pack(stem, B):
            t = text(p)
            if "Traceback" not in t:
                return "cmp: identical" in t
    return False


print("Container (GQZ2) and zstd, fraction of the original file (%); zstd -3 whole file and Z1 (per type and field)")
print("file | original bytes | B = 64 | B = 256 | zstd -3 whole | zstd -3 Z1 | whole - B256 | restored (B 64, 256)")
for stem in FILES:
    s64, s256 = pack(stem, 64), pack(stem, 256)
    size = s256["original_bytes"]
    whole = int(re.search(r"^(\d+)$", text(f"{R}/zstd_whole/{stem}.txt"), re.MULTILINE).group(1))
    z1 = load(f"{R}/zstd_fields/{stem}.json")["level3"]["Z1_bytes"]
    f64, f256 = 100 * s64["packed_bytes"] / size, 100 * s256["packed_bytes"] / size
    print(
        f"{stem} | {size} | {f64:.4f} | {f256:.4f} | {100 * whole / size:.4f} | {100 * z1 / size:.4f} | "
        f"{100 * whole / size - f256:.2f} | {cmp_ok(stem, 64)}, {cmp_ok(stem, 256)}"
    )

print()
print("GPU decoder, kernels v3, GTX 1050 Ti: median of the timing rounds (repeats, 3) of total kernel seconds;")
print("GB/s = GGUF bytes / median kernel s; check = tensors equal to the CPU decoder in the --check-cpu pass")
print("file | B | rounds | median kernel s (max/min) | GB/s | decode3 share | restores identical | check")
for stem in FILES:
    for B in (64, 256):
        rs = []
        for base in (R, f"{d}/wide"):
            rs += [load(p) for p in glob.glob(f"{base}/repeats/*_{stem}_B{B}_v3_r*.json")]
        if not rs:
            print(f"{stem} | {B} | 0 | - | - | - | - | -")
            continue
        ks = [r["kernel_s"] for r in rs]
        dec = statistics.median(r["per_kernel_s"]["decode3"] / r["kernel_s"] for r in rs)
        chk = None
        for base in (R, f"{d}/wide"):
            for p in glob.glob(f"{base}/*_{stem}_B{B}_v3_check.json"):
                chk = all(x["equal_to_cpu"] for x in load(p)["rows"])
        # a file redone with the wide-offset code (wide/) is counted from that run only: the first run had no
        # container for it (the packer refused it)
        base = f"{d}/wide" if glob.glob(f"{d}/wide/*_{stem}_B{B}_v3_time.json") else R
        logs = "".join(text(p) for p in glob.glob(f"{base}/run_*.log") + glob.glob(f"{base}/repeats/run_*.log"))
        ident = len(re.findall(rf"{re.escape(stem)} B={B} .*IDENTICAL", logs))
        diff = len(re.findall(rf"{re.escape(stem)} B={B} .*DIFFERENT", logs))
        med = statistics.median(ks)
        print(
            f"{stem} | {B} | {len(ks)} | {med:.3f} ({max(ks) / min(ks):.2f}) | {rs[0]['bytes'] / med / 1e9:.2f} | "
            f"{dec:.2f} | {ident} of {ident + diff} | {chk}"
        )
