#!/usr/bin/env python3
"""Tables of results/generation: A generation by path, B host phases and nodes, C variations, D the batch 512 comparison. Run in this directory."""

import collections
import glob
import re
import statistics as st
from pathlib import Path


def rounds(f):
    p, g = [], []
    tok = None
    for l in Path(f).read_text(errors="replace").splitlines():
        m = re.match(r"round (\d+) prompt_ms ([\d.]+)", l)
        if m:
            p.append(float(m[2]))
        m = re.match(
            r"round (\d+) gen n=(\d+) total_ms ([\d.]+) median_token_ms ([\d.]+) llama_decode_median ([\d.]+) get_logits_median ([\d.]+) argmax_median ([\d.]+) piece_median ([\d.]+) hash (\w+)",
            l,
        )
        if m:
            g.append(
                {
                    "n": int(m[2]),
                    "total": float(m[3]),
                    "med": float(m[4]),
                    "dec": float(m[5]),
                    "get": float(m[6]),
                    "arg": float(m[7]),
                    "hash": m[9],
                }
            )
        if l.startswith("tokens"):
            tok = l.split()[1:]
    return p, g, tok


print(
    "== A: generation, 32-token prompt, 128 tokens; three processes of three rounds, rounds 2-3 of each"
)
ref = None
for p in ["gguf", "slot", "fused", "live", "gqz", "f16gguf", "f16live"]:
    t, h, tok = [], set(), None
    for f in sorted(glob.glob(f"A_{p}_r*.out")):
        _, g, tk = rounds(f)
        t += [x["med"] for x in g[1:]]
        h |= {x["hash"] for x in g}
        tok = tk
    if p == "gguf":
        ref = tok
        base = st.median(t)
    same = sum(a == b for a, b in zip(tok, ref))
    print(
        f"{p}: median ms per token {st.median(t):.2f} (range {min(t):.2f}-{max(t):.2f}), / gguf {st.median(t) / base:.3f}, hashes {len(h)}, tokens equal to gguf {same}/{len(ref)}"
    )

print(
    "\n== B: host phases, no node waits (hostonly); us per token in generation, ms in the 512-token prompt's process"
)
for p in ["gguf", "slot", "fused", "live"]:
    c = collections.OrderedDict()
    for l in Path(f"B_{p}_hostonly.err").read_text(errors="replace").splitlines():
        m = re.match(r"PROF gen0 host (\w+) n=(\d+) us=(\d+)", l)
        if m:
            c[m[1]] = (int(m[2]), int(m[3]))
    _, g, _ = rounds(f"B_{p}_hostonly.out")
    tot = g[0]["total"] * 1000
    print(
        p,
        f"total {tot / g[0]['n']:.0f} us/token;",
        ", ".join(f"{k} {v[1] / g[0]['n']:.0f}" for k, v in c.items()),
    )


def nodes(f, phase):
    d = collections.Counter()
    n = collections.Counter()
    for l in Path(f).read_text(errors="replace").splitlines():
        m = re.match(rf"PROF {phase} node (.*) n=(\d+) us=(\d+)", l)
        if m:
            k = re.sub(r"node_\d+", "node", m[1]).strip()
            d[k] += int(m[3])
            n[k] += int(m[2])
    return d, n


for phase, file in (("gen0", "gen"), ("prompt0", "prompt")):
    for p in ["gguf", "slot", "fused", "live"]:
        d, n = nodes(f"B_{p}_{file}.err", phase)
        tot = sum(d.values())
        ops = collections.Counter()
        for k, v in d.items():
            ops[k.split()[0]] += v
        print(
            f"\n-- {p} {file}: node time {tot / 1000:.1f} ms; by op: "
            + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in ops.most_common(8))
        )
        for k, v in d.most_common(10):
            print(f"   {100 * v / tot:5.1f}% {v / 1000:9.1f} ms n={n[k]:5d} {k}")

print("\n== C: variations; prompt ms per token (rounds 2-3) and generated ms per token")
for p in ["gguf", "slot", "fused"]:
    for np_ in (32, 128, 512, 2048):
        s = []
        for ub in (32, 128, 512):
            q, g, _ = rounds(f"C_{p}_np{np_}_ub{ub}.out")
            s.append(
                f"ub{ub}: prompt {st.median(q[1:]) / np_:.2f}, gen {st.median(x['med'] for x in g[1:]):.1f}"
            )
        print(p, f"np{np_}", "; ".join(s))
    for c in (128, 512, 2048, 8192):
        q, g, _ = rounds(f"C_{p}_full{c}.out")
        print(
            p,
            f"context {c}, filled to {c - 72}: prompt {q[-1]:.0f} ms, gen {g[-1]['med']:.1f} ms per token",
        )
    for t in (1, 2, 4):
        q, g, _ = rounds(f"C_{p}_t{t}.out")
        print(p, f"threads {t}: gen {g[-1]['med']:.1f} ms per token")

print("\n== D: 512-token prompt, 15 processes in turn, 4 passes each")
res = {}
for mode in ("last", "all"):
    for p in ("gguf", "gqz", "slot"):
        first, later = [], []
        for f in sorted(glob.glob(f"D_{mode}_{p}_r*.out")):
            q, _, _ = rounds(f)
            first.append(q[0])
            later += q[1:]
        res[(mode, p)] = (first, later)
    bf, bl = res[(mode, "gguf")]
    for p in ("gguf", "gqz", "slot"):
        f, l = res[(mode, p)]
        print(
            f"{mode} {p}: first pass median {st.median(f):.1f} ms ({min(f):.1f}-{max(f):.1f}) / gguf {st.median(f) / st.median(bf):.3f}; later passes median {st.median(l):.1f} ({min(l):.1f}-{max(l):.1f}), quartiles {st.quantiles(l, n=4)[0]:.1f}-{st.quantiles(l, n=4)[2]:.1f}, / gguf {st.median(l) / st.median(bl):.3f}"
        )
