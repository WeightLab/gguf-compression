"""Per kernel, from the disassembly of one library: instructions in all, stack accesses (LDL, STL with c[0x0][0x20] frames seen as frame size), loads from shared memory.
    python3 kernel_frames.py lib.so out.tsv
"""
import re, subprocess, sys, tempfile, glob, os
lib, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
CU = os.path.expanduser("~/cuda-12.6/bin/cuobjdump")
K = re.compile(r"(mul_mat_q|mul_mat_vec_q)IL9ggml_type(8|12|14|23)E(Li(8|16|24|32|40|48|64)ELb0EL9ggml_prec\d+E|Li[1-8]ELb0ELb0ELb0E)Ev")
rows = []
with tempfile.TemporaryDirectory() as d:
    subprocess.run([CU, "-xelf", "all", lib], cwd=d, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in sorted(glob.glob(d + "/*.sm_61.cubin")):
        with open(f, "rb") as h:
            if not re.search(rb"mul_mat_q|mul_mat_vec_q", h.read()):
                continue
        e = subprocess.run([CU, "-elf", f], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
        fr = {}
        for m in re.finditer(r"EIATTR_FRAME_SIZE\s+Format:\s+EIFMT_SVAL\s+Value:\s+function: (\S+)\s+(?:frame )?size[:=]?\s*(\S+)", e):
            fr[m[1]] = m[2]
        for m in re.finditer(r"EIATTR_MAX_STACK_SIZE\s+Format:\s+EIFMT_SVAL\s+Value:\s+function: (\S+)\s+(?:max )?(?:stack )?size[:=]?\s*(\S+)", e):
            fr[m[1] + "#s"] = m[2]
        s = subprocess.run([CU, "-sass", f], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
        cur = None; c = None
        def flush():
            if cur:
                m = K.search(cur)
                if m:
                    rows.append((m[1], m[2], m[3], c["n"], c["stl"], c["ldl"], c["lds"], c["sts"], c["ld"], c["sync"], fr.get(cur, "-"), fr.get(cur + "#s", "-")))
        for line in s.splitlines():
            if "Function :" in line:
                flush(); cur = line.split("Function :")[1].strip(); c = dict(n=0, stl=0, ldl=0, lds=0, sts=0, ld=0, sync=0)
            elif cur and "/* 0x" not in line.split("*/")[0] if False else (cur and re.search(r"/\*[0-9a-f]{4,}\*/", line)):
                ins = line.split("*/", 1)[1].strip()
                ins = re.sub(r"^@!?P?T?\d?\s*", "", ins).split()
                if not ins: continue
                c["n"] += 1
                op = ins[0].split(".")[0]
                if op == "LD" and "l[" in line: c["ldl"] += 1
                elif op == "ST" and "l[" in line: c["stl"] += 1
                elif op == "LD" and "s[" in line: c["lds"] += 1
                elif op == "ST" and "s[" in line: c["sts"] += 1
                elif op == "LDL": c["ldl"] += 1
                elif op == "STL": c["stl"] += 1
                elif op == "LDS": c["lds"] += 1
                elif op == "STS": c["sts"] += 1
                elif op in ("LD", "LDG", "LDC"): c["ld"] += 1
                elif op in ("BAR", "SYNC", "SSY", "PBK"): c["sync"] += 1
        flush()
rows.sort()
with open(out, "w") as o:
    o.write("kernel\ttype\targs\tinstructions\tSTL\tLDL\tLDS\tSTS\tLD\tsync\tframe\tstack\n")
    for r in rows:
        o.write("\t".join(map(str, r)) + "\n")
print(lib.split("/")[-2], len(rows))
