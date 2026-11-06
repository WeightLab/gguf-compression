"""Per kernel, from the disassembly of one library: instructions in all, then stack (LDL, STL), shared memory (LDS, STS) and other loads (LD), and control (sync: BAR, SYNC, SSY, PBK). Static counts, not executed ones.

The last two columns stay "-": the ELF's frame and stack attributes did not parse with the patterns used, and nothing relies on them.

    python3 kernel_frames.py lib.so out.tsv
"""

import glob
import os
import re
import subprocess
import sys
import tempfile

lib, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
CU = os.path.expanduser("~/cuda-12.6/bin/cuobjdump")
K = re.compile(
    r"(mul_mat_q|mul_mat_vec_q)IL9ggml_type(8|12|14|23)E(Li(8|16|24|32|40|48|64)ELb0EL9ggml_prec\d+E|Li[1-8]ELb0ELb0ELb0E)Ev"
)
NAMES = {
    "LDL": "ldl",
    "STL": "stl",
    "LDS": "lds",
    "STS": "sts",
    "LD": "ld",
    "LDG": "ld",
    "LDC": "ld",
    "BAR": "sync",
    "SYNC": "sync",
    "SSY": "sync",
    "PBK": "sync",
}


def count_kernels(sass):
    """(kernel name, counts) for each function of a disassembly."""
    found = []
    for line in sass.splitlines():
        if "Function :" in line:
            found.append(
                (
                    line.split("Function :")[1].strip(),
                    dict.fromkeys(("n", "stl", "ldl", "lds", "sts", "ld", "sync"), 0),
                )
            )
        elif found and re.search(r"/\*[0-9a-f]{4,}\*/", line):
            ins = re.sub(r"^@!?P?T?\d?\s*", "", line.split("*/", 1)[1].strip()).split()
            if not ins:
                continue
            c = found[-1][1]
            c["n"] += 1
            op = ins[0].split(".")[0]
            if op == "LD" and "l[" in line:
                c["ldl"] += 1
            elif op == "ST" and "l[" in line:
                c["stl"] += 1
            elif op == "LD" and "s[" in line:
                c["lds"] += 1
            elif op == "ST" and "s[" in line:
                c["sts"] += 1
            elif op in NAMES:
                c[NAMES[op]] += 1
    return found


rows = []
with tempfile.TemporaryDirectory() as d:
    subprocess.run(
        [CU, "-xelf", "all", lib],
        cwd=d,
        stdin=subprocess.DEVNULL,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for f in sorted(glob.glob(d + "/*.sm_61.cubin")):
        with open(f, "rb") as h:
            if not re.search(rb"mul_mat_q|mul_mat_vec_q", h.read()):
                continue
        s = subprocess.run(
            [CU, "-sass", f],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
        ).stdout
        for name, c in count_kernels(s):
            m = K.search(name)
            if m:
                rows.append(
                    (
                        m[1],
                        m[2],
                        m[3],
                        c["n"],
                        c["stl"],
                        c["ldl"],
                        c["lds"],
                        c["sts"],
                        c["ld"],
                        c["sync"],
                        "-",
                        "-",
                    )
                )
rows.sort()
with open(out, "w") as o:
    o.write(
        "kernel\ttype\targs\tinstructions\tSTL\tLDL\tLDS\tSTS\tLD\tsync\tframe\tstack\n"
    )
    o.writelines("\t".join(map(str, r)) + "\n" for r in rows)
print(lib.split("/")[-2], len(rows))
