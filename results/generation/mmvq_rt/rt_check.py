"""Section 87 (predictions RT): checks of LLAMA_MMVQ_PLAIN / LLAMA_MMVQ_FUSED on run_rt.sh's output.

    python3 rt_check.py <phase dir> <old dir>     # exit 1 if any check fails

Files `<type>_<mode>_<K>_<N>_<setting>.json` (mmvq_shapes' JSON line) and `.err` (stderr, LLAMA_MMVQ_LOG=1); setting is
`table` (no variable), `w<W>r<R>` (the variable of the mode set to WxR), `cross` (the other mode's variable set to 1x4)
or `bad` (the mode's variable set to 3x1). Checks:
- table: output bytes (out_fnv) equal to the old library's (old dir), and no "set by" in the log;
- w<W>r<R>: a log line "threads 32W, rows per block R, small_k 0, fused F ... set by LLAMA_MMVQ_<MODE>", relative L2
  against the host under 1e-2, and the same bytes for every R at one W (rows per block do not change the sums);
- cross and bad: no "set by" line and the table's bytes; bad also prints "ignored".
"""

import json
import re
import sys
from pathlib import Path

NAME = re.compile(
    r"^(\w+?)_(plain|glu)_(\d+)_(\d+)_(table|cross|bad|w(\d)r(\d))\.json$"
)
REL_MAX = 1e-2


def load(d: Path) -> dict:
    out = {}
    for p in sorted(d.glob("*.json")):
        m = NAME.match(p.name)
        if not m:
            continue
        txt = p.read_text().strip()
        rec = json.loads(txt.splitlines()[-1]) if txt else {}
        err = p.with_suffix(".err")
        rec["err"] = err.read_text(errors="replace") if err.exists() else ""
        out[(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))] = rec
    return out


def check(new: dict, old: dict) -> list[str]:
    fails = []
    cases = sorted({k[:4] for k in new})
    for c in cases:
        t, mode, k, n = c
        tag = f"{t} {mode} K {k} N {n}"
        var = "LLAMA_MMVQ_FUSED" if mode == "glu" else "LLAMA_MMVQ_PLAIN"
        fused = 1 if mode == "glu" else 0
        table = new.get((*c, "table"))
        if table is None:
            fails.append(f"{tag}: no table run")
            continue
        o = old.get((*c, "table"))
        if o is None or o.get("out_fnv") != table.get("out_fnv"):
            fails.append(
                f"{tag} table: bytes {table.get('out_fnv')} against the old library's {o and o.get('out_fnv')}"
            )
        for s in ("table", "cross", "bad"):
            r = new.get((*c, s))
            if r is None:
                fails.append(f"{tag} {s}: missing")
                continue
            if "set by" in r["err"]:
                fails.append(f"{tag} {s}: a launch was set by a variable")
            if r.get("out_fnv") != table.get("out_fnv"):
                fails.append(f"{tag} {s}: bytes differ from the table's")
        if (
            "bad" in [x[4] for x in new if x[:4] == c]
            and "ignored" not in new[(*c, "bad")]["err"]
        ):
            fails.append(f"{tag} bad: no warning")
        by_w: dict = {}
        for w in (1, 2, 4):
            for rr in (1, 2, 4):
                s = f"w{w}r{rr}"
                r = new.get((*c, s))
                if r is None:
                    fails.append(f"{tag} {s}: missing")
                    continue
                want = (
                    f"threads {32 * w}, rows per block {rr}, small_k 0, fused {fused}"
                )
                lines = [x for x in r["err"].splitlines() if f"set by {var}" in x]
                if not lines or not all(want in x for x in lines):
                    fails.append(f"{tag} {s}: log {lines[:1]} lacks '{want}'")
                rel = r.get("rel_l2")
                if rel is None or not rel < REL_MAX:
                    fails.append(f"{tag} {s}: rel_l2 {rel}")
                by_w.setdefault(w, set()).add(r.get("out_fnv"))
        for w, f in by_w.items():
            if len(f) != 1:
                fails.append(
                    f"{tag} w{w}: bytes differ across rows per block: {sorted(map(str, f))}"
                )
    return fails


def main():
    new, old = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    fails = check(new, old)
    print(
        f"{len(new)} runs, {len({k[:4] for k in new})} cases, {len(fails)} failed checks"
    )
    for f in fails:
        print("FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
