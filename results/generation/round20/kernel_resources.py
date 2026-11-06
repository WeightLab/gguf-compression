"""Kernel resources from one libggml-cuda: for mul_mat_q and mul_mat_vec_q, registers (high byte of sh_info of .text, read from the ELF, checked against the probe of known registers in RESULTS.md section 38) and code bytes. A third argument gives another name pattern, for the probes.
python3 kernel_resources.py lib.so out.tsv
"""

import glob
import os
import re
import subprocess
import sys
import tempfile

lib, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
CU = os.path.expanduser("~/cuda-12.6/bin/cuobjdump")
K = re.compile(r"(mul_mat_q|mul_mat_vec_q)IL9ggml_type(\d+)E(.*?)Ev")
P = sys.argv[3] if len(sys.argv) > 3 else None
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
            if not re.search(
                rb"mul_mat_q|mul_mat_vec_q|gqz_reg_probe|gqz_icache_probe", h.read()
            ):
                continue
        t = subprocess.run(
            ["readelf", "-S", "-W", f],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
        ).stdout
        secs = {}
        for line in t.splitlines():
            m = re.match(
                r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+\S+\s+\S+\s+([0-9a-f]+)\s+\S+\s+\S*\s*\d+\s+(\d+)\s+\d+",
                line,
            )
            if m:
                secs[m[1]] = (int(m[2], 16), int(m[3]))
        for name, (size, info) in secs.items():
            if not name.startswith(".text."):
                continue
            if P and P in name:
                rows.append((P, "-", name[6:][:70], info >> 24, size, 0))
                continue
            m = K.search(name)
            if not m:
                continue
            kern = name[6:]
            sh = secs.get(".nv.shared." + kern, (0, 0))[0]
            rows.append((m[1], m[2], m[3], info >> 24, size, sh))
rows.sort()
with open(out, "w") as o:
    o.write("kernel\ttype\targs\tregs\ttext_bytes\tshared_section\n")
    o.writelines("\t".join(map(str, r)) + "\n" for r in rows)
print(lib.split("/")[-2], len(rows))
