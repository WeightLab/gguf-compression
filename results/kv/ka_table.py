"""Section 85 (predictions KA, KB): KV cache types in llama.cpp, from run_ka.sh's output directory.

    python ka_table.py <dir>     # ka_table.json in that dir, summary printed

Quality: `kld_<config>_<text>_c<context>.out` from llama-perplexity --kl-divergence against the default f16 cache's
logits (`Mean KLD`, `Same top p`, `Mean PPL(Q)/PPL(base)`). Memory: the `llama_kv_cache: size` line of the `.err`, and
whether flash attention fell back to converting K and V to f16. Speed: `bench_<config>.jsonl` from llama-bench,
tokens/s per (prompt, generated, depth) test, and each configuration's rate / f16's at the same test (above 1 is
faster than f16).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

KLD = re.compile(r"^kld_(\w+?)_(\w+)_c(\d+)\.out$")
MEAN_KLD = re.compile(r"^Mean\s+KLD:\s*(-?[0-9.]+)\s*±\s*([0-9.]+)")
TOP = re.compile(r"^Same top p:\s*([0-9.]+)\s*±\s*([0-9.]+)")
RATIO = re.compile(r"^Mean PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)")
KV = re.compile(
    r"llama_kv_cache: size = +([0-9.]+) MiB .*K \((\w+)\): +([0-9.]+) MiB, V \((\w+)\): +([0-9.]+) MiB"
)
FALLBACK = "converting K and V to f16"


def quality(d: Path) -> dict:
    out = {}
    for p in sorted(d.glob("kld_*.out")):
        m = KLD.match(p.name)
        if not m:
            continue
        cfg, text, ctx = m.group(1), m.group(2), int(m.group(3))
        rec = {}
        for line in p.read_text(errors="replace").splitlines():
            for key, rx in (("kld", MEAN_KLD), ("top", TOP), ("ppl_ratio", RATIO)):
                mm = rx.match(line)
                if mm and key not in rec:
                    rec[key] = float(mm.group(1))
                    if key in ("kld", "top"):
                        rec[key + "_pm"] = float(mm.group(2))
        err = p.with_suffix(".err")
        if err.exists():
            e = err.read_text(errors="replace")
            mm = KV.search(e)
            if mm:
                rec["kv_mib"] = float(mm.group(1))
                rec["k_type"], rec["v_type"] = mm.group(2), mm.group(4)
            rec["fa_fallback"] = FALLBACK in e
        out.setdefault(cfg, {})[f"{text}_c{ctx}"] = rec
    return out


def speed(d: Path) -> dict:
    rates = {}
    for p in sorted(d.glob("bench_*.jsonl")):
        cfg = p.stem[len("bench_") :]
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            test = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            rates.setdefault(cfg, {})[f"{test}@d{r['n_depth']}"] = r["avg_ts"]
        err = p.with_suffix(".err")
        if err.exists() and cfg in rates:
            rates[cfg]["fa_fallback"] = FALLBACK in err.read_text(errors="replace")
    out = {}
    base = rates.get("f16", {})
    for cfg, r in rates.items():
        out[cfg] = {
            k: {"ts": v, "over_f16": v / base[k] if k in base else None}
            for k, v in r.items()
            if k != "fa_fallback"
        }
        out[cfg]["fa_fallback"] = r.get("fa_fallback")
    return out


def main():
    d = Path(sys.argv[1])
    res = {"quality": quality(d), "speed": speed(d)}
    (d / "ka_table.json").write_text(json.dumps(res, indent=1) + "\n")
    for cfg, r in res["quality"].items():
        cells = "  ".join(
            f"{k} KLD {v.get('kld', float('nan')):.5f} top {v.get('top', float('nan')):.2f}"
            for k, v in sorted(r.items())
        )
        kv = next((v.get("kv_mib") for v in r.values() if "kv_mib" in v), None)
        print(f"{cfg:9s} kv {kv} MiB  {cells}")
    for cfg, r in res["speed"].items():
        cells = "  ".join(
            f"{k} {v['ts']:.1f} ({v['over_f16']:.3f})"
            for k, v in sorted(r.items())
            if isinstance(v, dict) and v["over_f16"] is not None
        )
        print(f"{cfg:9s} {'FALLBACK ' if r.get('fa_fallback') else ''}{cells}")


if __name__ == "__main__":
    main()
