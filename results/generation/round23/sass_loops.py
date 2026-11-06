"""Size of each kernel per architecture and its backward branches, from `cuobjdump -sass -fun NAME lib`. A backward branch marks a loop.

    python3 sass_loops.py sass_NAME.txt ...

Addresses are read from the disassembly. Static: says what the code is, not what runs most.
"""

import re
import sys

ADDR = re.compile(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;?\s*(/\*.*)?$")
BRANCH = re.compile(r"\bBRA\b.*?(0x[0-9a-f]+)")


def main():
    for path in sys.argv[1:]:
        with open(path) as f:
            text_all = f.read()
        for sec in re.split(r"(?=\n\s*Fatbin (?:elf|ptx) code:)", text_all):
            arch = re.search(r"arch = (\S+)", sec)
            ins = [
                (int(m[1], 16), m[2]) for m in map(ADDR.match, sec.splitlines()) if m
            ]
            if not arch or not ins:
                continue
            print(
                f"{path.split('/')[-1]} {arch[1]}: {len(ins)} instructions, {ins[-1][0] + 8} bytes"
            )
            loops = []
            for addr, text in ins:
                b = BRANCH.search(text)
                if b and int(b[1], 16) <= addr:
                    loops.append((int(b[1], 16), addr))
            for first, last in sorted(loops):
                print(f"  loop {first:#x}-{last:#x} {last - first + 8} bytes")


if __name__ == "__main__":
    main()
