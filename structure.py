"""Is there spatial structure in BF16 weight matrices, as stored and after reordering FFN
neurons? IDEAS.md step 1 (Gaussian splats) and the neuron-reordering question.

Per matrix (float32 from the file's BF16):
- r_h, r_v: correlation between horizontally / vertically adjacent weights;
- lowfreq: share of energy in the low-frequency quarter of the 2D Fourier transform
  (|f| < 1/4 of the band on both axes; white noise: 25%), over tiles of at most 4096 rows;
- sv10, sv25: share of energy (sum of squared singular values) in the largest 10% / 25%
  of singular values (from the eigenvalues of the smaller Gram matrix, float64);
- H(e), H(e|left), H(e|up): entropy of the BF16 exponent, alone and given the adjacent
  exponent (order-1 context), bits per weight.
Then per layer the FFN neurons are reordered (greedy chain on the cosine similarity of
[gate row, up row, down column]) and the same is measured along the reordered axis
(vertical for gate and up, horizontal for down). The orders are saved for
validate_reorder.py, which checks that the reordered model computes the same thing.

    python structure.py models/Qwen3-0.6B/model.safetensors --out results/structure
"""

import argparse
import json
import pathlib
import struct
import time

import numpy as np


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def load_bf16(path, header, base, name):
    """A BF16 tensor as uint16 (memory-mapped), from the safetensors header."""
    t = header[name]
    if t["dtype"] != "BF16":
        raise ValueError(f"{name}: dtype {t['dtype']}, expected BF16")
    start, _ = t["data_offsets"]
    return np.memmap(path, dtype=np.uint16, mode="r", offset=base + start, shape=tuple(t["shape"]))


def to_f32(u16):
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


CHUNK = 8192  # rows per slice: bounded memory on the embedding


def neighbour_corr(w, axis):
    """Pearson correlation of each weight with its right (axis=1) or lower (axis=0)
    neighbour, accumulated in float64 over row slices."""
    acc = np.zeros(5)  # sum a, sum b, sum aa, sum bb, sum ab
    n = 0
    for i in range(0, w.shape[0], CHUNK):
        if axis == 1:
            x = w[i : i + CHUNK].astype(np.float64)
            a, b = x[:, :-1], x[:, 1:]
        else:
            x = w[i : i + CHUNK + 1].astype(np.float64)
            a, b = x[:-1], x[1:]
        acc += [a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum()]
        n += a.size
    sa, sb, saa, sbb, sab = acc
    cov = sab - sa * sb / n
    return float(cov / np.sqrt((saa - sa * sa / n) * (sbb - sb * sb / n)))


def lowfreq_share(w, tile=4096):
    lo = tot = 0.0
    for i in range(0, w.shape[0], tile):
        x = w[i : i + tile]
        p = np.abs(np.fft.fft2(x.astype(np.float32))) ** 2
        fy = np.abs(np.fft.fftfreq(x.shape[0]))[:, None] < 0.25
        fx = np.abs(np.fft.fftfreq(x.shape[1]))[None, :] < 0.25
        lo += float(p[fy & fx].sum())
        tot += float(p.sum())
    return lo / tot


def sv_shares(w):
    if w.shape[0] >= w.shape[1]:  # Gram matrix of the smaller side, summed over row slices
        g = sum(x.T @ x for x in (w[i : i + CHUNK].astype(np.float64) for i in range(0, w.shape[0], CHUNK)))
    else:
        m = w.astype(np.float64)
        g = m @ m.T
    ev = np.sort(np.clip(np.linalg.eigvalsh(g), 0, None))[::-1]
    k10, k25 = max(1, len(ev) // 10), max(1, len(ev) // 4)
    return float(ev[:k10].sum() / ev.sum()), float(ev[:k25].sum() / ev.sum())


def entropy_counts(c):
    c = c[c > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def exp_entropies(u16):
    """H(e), H(e | left neighbour), H(e | upper neighbour), bits per weight; counts over
    row slices (a slice carries one extra row for the vertical pairs)."""
    c1 = np.zeros(256, np.int64)
    jl, pl, ju, pu = (np.zeros(n, np.int64) for n in (65536, 256, 65536, 256))
    rows = u16.shape[0]
    for i in range(0, rows, CHUNK):
        e = ((np.asarray(u16[i : i + CHUNK + 1]) >> 7) & 0xFF).astype(np.int32)
        own = e[: min(CHUNK, rows - i)]
        c1 += np.bincount(own.ravel(), minlength=256)
        jl += np.bincount((own[:, :-1] * 256 + own[:, 1:]).ravel(), minlength=65536)
        pl += np.bincount(own[:, :-1].ravel(), minlength=256)
        ju += np.bincount((e[:-1] * 256 + e[1:]).ravel(), minlength=65536)
        pu += np.bincount(e[:-1].ravel(), minlength=256)
    h = entropy_counts(c1)
    return h, entropy_counts(jl) - entropy_counts(pl), entropy_counts(ju) - entropy_counts(pu)


def measure(u16):
    w = to_f32(u16)
    r = {"shape": list(u16.shape)}
    r["r_h"] = neighbour_corr(w, 1)
    r["r_v"] = neighbour_corr(w, 0)
    r["lowfreq"] = lowfreq_share(w)
    r["sv10"], r["sv25"] = sv_shares(w)
    r["H_e"], r["H_e_left"], r["H_e_up"] = exp_entropies(u16)
    return r


def greedy_chain(sig):
    """Order of rows: start at the largest-norm row, then always the most cosine-similar
    remaining row. Returns (order, mean adjacent cosine before, after)."""
    x = sig / np.linalg.norm(sig, axis=1, keepdims=True)
    s = x @ x.T
    n = len(s)
    before = float(np.mean(np.sum(x[:-1] * x[1:], axis=1)))
    order = [int(np.argmax(np.linalg.norm(sig, axis=1)))]
    used = np.zeros(n, bool)
    used[order[0]] = True
    for _ in range(n - 1):
        row = np.where(used, -np.inf, s[order[-1]])
        nxt = int(np.argmax(row))
        order.append(nxt)
        used[nxt] = True
    order = np.array(order)
    after = float(np.mean(np.sum(x[order][:-1] * x[order][1:], axis=1)))
    return order, before, after


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("safetensors")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    header, base = st_header(a.safetensors)
    header.pop("__metadata__", None)
    t0 = time.time()
    rows, reorder, perms = [], [], {}
    names = sorted(n for n in header if len(header[n]["shape"]) == 2)
    for name in names:
        u = load_bf16(a.safetensors, header, base, name)
        r = {"name": name, **measure(u)}
        rows.append(r)
        print(
            f"{name:45s} r_h {r['r_h']:+.4f} r_v {r['r_v']:+.4f} lowfreq {r['lowfreq']:.4f}"
            f" sv10 {r['sv10']:.3f} sv25 {r['sv25']:.3f} H(e) {r['H_e']:.4f}"
            f" |left {r['H_e_left']:.4f} |up {r['H_e_up']:.4f}",
            flush=True,
        )
    layers = sorted({int(n.split(".")[2]) for n in names if n.startswith("model.layers.")})
    for i in layers:
        p = f"model.layers.{i}.mlp."
        g, up, dn = (load_bf16(a.safetensors, header, base, p + k + "_proj.weight") for k in ("gate", "up", "down"))
        sig = np.concatenate([to_f32(g), to_f32(up), to_f32(dn).T], axis=1)
        order, cos_before, cos_after = greedy_chain(sig)
        perms[f"layer{i}"] = order
        rr = {"layer": i, "cos_adjacent_before": cos_before, "cos_adjacent_after": cos_after}
        for k, m in (("gate", np.asarray(g)[order]), ("up", np.asarray(up)[order])):
            w = to_f32(m)
            h, _, h_up = exp_entropies(m)
            rr[k] = {"r_along": neighbour_corr(w, 0), "lowfreq": lowfreq_share(w), "H_e": h, "H_e_along": h_up}
        m = np.asarray(dn)[:, order]
        w = to_f32(m)
        h, h_left, _ = exp_entropies(m)
        rr["down"] = {"r_along": neighbour_corr(w, 1), "lowfreq": lowfreq_share(w), "H_e": h, "H_e_along": h_left}
        reorder.append(rr)
        print(
            f"layer {i:2d} reordered: cos adjacent {cos_before:.4f} -> {cos_after:.4f};"
            + "".join(f" {k} r {rr[k]['r_along']:+.4f} lowfreq {rr[k]['lowfreq']:.4f}" for k in ("gate", "up", "down")),
            flush=True,
        )
    np.savez(out / "ffn_orders.npz", **perms)
    with open(out / "structure.json", "w") as f:
        json.dump({"seconds": round(time.time() - t0, 1), "matrices": rows, "reorder": reorder}, f, indent=1)


if __name__ == "__main__":
    main()
