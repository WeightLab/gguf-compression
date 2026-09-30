"""Summary of results/structure/structure.json (structure.py output).

python structure_summary.py > results/structure/summary.txt
"""

import json

import numpy as np

import structure as st

with open("results/structure/structure.json") as f:
    d = json.load(f)
M, R = d["matrices"], d["reorder"]


def q(v):
    v = np.asarray(v)
    return f"min {v.min():+.4f} median {np.median(v):+.4f} max {v.max():+.4f}"


print(f"{len(M)} matrices")
print("r_h", q([m["r_h"] for m in M]))
print("r_v", q([m["r_v"] for m in M]))
print("|r| <= 0.05 on both axes:", sum(abs(m["r_h"]) <= 0.05 and abs(m["r_v"]) <= 0.05 for m in M))
print("lowfreq", q([m["lowfreq"] for m in M]))
print("lowfreq in 0.23-0.27:", sum(0.23 <= m["lowfreq"] <= 0.27 for m in M))
print("sv10", q([m["sv10"] for m in M]))
print("sv25", q([m["sv25"] for m in M]))
print("H(e)", q([m["H_e"] for m in M]))
print("H(e)-H(e|left)", q([m["H_e"] - m["H_e_left"] for m in M]))
print("H(e)-H(e|up)", q([m["H_e"] - m["H_e_up"] for m in M]))
for kind in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens"):
    s = [m for m in M if kind in m["name"]]
    print(
        f"  {kind:12s} n={len(s):2d} r_h {np.median([m['r_h'] for m in s]):+.4f} r_v {np.median([m['r_v'] for m in s]):+.4f}"
        f" lowfreq {np.median([m['lowfreq'] for m in s]):.4f} sv10 {np.median([m['sv10'] for m in s]):.3f}"
        f" sv25 {np.median([m['sv25'] for m in s]):.3f}"
        f" gain|left {np.median([m['H_e'] - m['H_e_left'] for m in s]):.4f} gain|up {np.median([m['H_e'] - m['H_e_up'] for m in s]):.4f}"
    )
outliers = [m for m in M if abs(m["r_h"]) > 0.05 or abs(m["r_v"]) > 0.05 or not 0.23 <= m["lowfreq"] <= 0.27]
print(f"outside |r|<=0.05 or lowfreq 0.23-0.27: {len(outliers)}")
for m in outliers:
    print(f"  {m['name']:45s} r_h {m['r_h']:+.4f} r_v {m['r_v']:+.4f} lowfreq {m['lowfreq']:.4f}")
print("reordered FFN neurons, 28 layers:")
print("cos adjacent before", q([r["cos_adjacent_before"] for r in R]), "after", q([r["cos_adjacent_after"] for r in R]))
for k in ("gate", "up", "down"):
    print(
        f"  {k:4s} r_along {q([r[k]['r_along'] for r in R])} | lowfreq {q([r[k]['lowfreq'] for r in R])}"
        f" | H(e)-H(e|along) {q([r[k]['H_e'] - r[k]['H_e_along'] for r in R])}"
    )
print("reference: Gaussian noise (seed 0), same measures:")
rng = np.random.default_rng(0)
for shape in ((3072, 1024), (1024, 3072), (2048, 1024), (1024, 1024)):
    x = rng.standard_normal(shape).astype(np.float32)
    s10, s25 = st.sv_shares(x)
    print(f"  {shape}: sv10 {s10:.4f} sv25 {s25:.4f} lowfreq {st.lowfreq_share(x):.4f}")
