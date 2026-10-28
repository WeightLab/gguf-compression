"""How much smaller can Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS tensors get losslessly? The
general form of q8_measure.py, with the same coding, per tensor:

- q (8, 6, 5 or 4 bits): entropy; a Huffman code (lengths limited to 32 bits), table
  counted as 5 bits per symbol of the alphabet; an index over q with B symbols per block,
  B in BLOCKS (64 as in idx8, 256 = one k-quant block, up to 2048), in two variants, each
  with a 32-bit offset per 32 blocks:
  - idx8's: 8 bits of length per block as (length - shortest), 255 = escape at 64 bits;
  - fixed width: per tensor, the fewest bits w that hold (length - shortest) of every
    block, w bits per block (+ 5 bits to store w);
- each metadata field (Q8_0: FP16 d; Q6_K: int8 scales, FP16 d; Q4_K and Q5_K: 6-bit
  scales and mins, FP16 d and dmin; IQ4_XS: 6-bit scales, FP16 d): entropy and a Huffman
  code with its table (integer fields: 5 bits per alphabet symbol; FP16 fields: 16 + 5
  bits per distinct value); a field is kept raw when that is smaller (flag bit not
  counted). Metadata has no index of its own: a decoder has to find it too (for example
  stored with each block of q), not counted.

Losslessness: for the tensors named in --verify, q is encoded and every 64-symbol block
decoded from its own offset (q8_measure.verify: offsets from the encoder; the index format
and the metadata codes are counted, not roundtripped). That the fields hold every bit of
a block is checked separately (kquants_check.py: repacking gives the file's bytes).

    python kq_measure.py FILE.gguf --out results/kq_measure_X.json [--verify NAME ...]
"""

import argparse
import json
import math
import time

import numpy as np

import gguf_read
import kquants
from q8_measure import SUPER, entropy, huffman_lengths, verify

STORED_BITS = {  # per field element
    "Q8_0": {"q": 8, "d": 16},
    "Q6_K": {"q": 6, "scales": 8, "d": 16},
    "Q4_K": {"q": 4, "scales": 6, "mins": 6, "d": 16, "dmin": 16},
    "Q5_K": {"q": 5, "scales": 6, "mins": 6, "d": 16, "dmin": 16},
    "IQ4_XS": {"q": 4, "scales": 6, "d": 16},
    "TQ2_0": {"q": 2, "d": 16},
}
ALPHABET = {"Q8_0": 256, "Q6_K": 64, "Q5_K": 32, "Q4_K": 16, "IQ4_XS": 16, "TQ2_0": 243}  # TQ2_0: 5-trit groups
GROUP = 5  # TQ2_0: trits coded in groups of 5 (3^5 = 243 symbols); the index counts groups
BLOCKS = (64, 256, 512, 1024, 2048)
SLICE_BLOCKS = 8192  # counts and per-symbol lengths in slices of 8192 largest blocks: bounded memory


def index_bits(block_bits):
    """Size of an idx8-style index for these per-block bit lengths, and its escapes."""
    nb = len(block_bits)
    esc = int((block_bits - block_bits.min() >= 255).sum())
    return nb * 8 + math.ceil(nb / SUPER) * 32 + esc * 64, esc


def index_bits_fixed(block_bits):
    """Size of an index with the fewest bits per block that hold every (length - shortest),
    and that width."""
    nb = len(block_bits)
    w = max(1, int(block_bits.max() - block_bits.min()).bit_length())
    return nb * w + math.ceil(nb / SUPER) * 32 + 5, w


def field_code(values):
    """(entropy bits, Huffman bits including table) for one metadata field."""
    if values.dtype == np.float16:
        c = np.bincount(values.view(np.uint16).reshape(-1), minlength=65536)
        table = 21 * int((c > 0).sum())
    else:
        c = np.bincount(values.view(np.uint8).reshape(-1), minlength=256)
        table = 5 * (256 if values.dtype == np.int8 else 64)
    if (c > 0).sum() == 1:  # one value: store it once (Huffman cannot go under 1 bit per symbol)
        return 0.0, 8 * values.dtype.itemsize
    lengths = huffman_lengths(c)
    return entropy(c) * c.sum(), int((c * lengths).sum()) + table


def trit_groups(t):
    """Codes 0-2 in groups of GROUP (base 3, first trit lowest); the tail is padded with
    code 1 (weight 0)."""
    pad = -len(t) % GROUP
    t = np.concatenate([t, np.ones(pad, np.uint8)]).reshape(-1, GROUP).astype(np.uint16)
    return (t * (3 ** np.arange(GROUP, dtype=np.uint16))).sum(1).astype(np.uint8), pad


def measure(kind, f, verify_it):
    q = f["q"].reshape(-1)
    n = q.size
    r = {"weights": n, "stored_bits": sum(STORED_BITS[kind][k] * f[k].size for k in STORED_BITS[kind])}
    if kind == "TQ2_0":  # single-trit statistics, then code 5-trit groups
        c = np.bincount(q, minlength=4)
        if c[3]:
            raise ValueError(f"code 3 occurs {c[3]} times: not ternary")
        lt = huffman_lengths(c[:3])
        r.update(
            trit_counts=c[:3].tolist(),
            trit_entropy_bits=entropy(c[:3]) * n,
            trit_huffman_bits=int((c[:3] * lt).sum()) + 5 * 3,
        )
        q, r["group_padding"] = trit_groups(q)
    step = max(BLOCKS) * SLICE_BLOCKS
    cq = sum(np.bincount(q[i : i + step], minlength=ALPHABET[kind]) for i in range(0, q.size, step))
    lq = huffman_lengths(cq)
    r.update(
        q_entropy_bits=entropy(cq) * q.size,
        q_huffman_bits=int((cq * lq).sum()) + 5 * ALPHABET[kind],
        q_max_code_length=int(lq.max()),
    )
    lq8 = lq.astype(np.uint8)
    sums = {b: [] for b in BLOCKS}
    for i in range(0, q.size, step):
        per_symbol = lq8[q[i : i + step]]
        for b in BLOCKS:  # a partial last block (5-trit groups) counts as a shorter block
            x = np.concatenate([per_symbol, np.zeros(-per_symbol.size % b, np.uint8)])  # zero-padded
            sums[b].append(x.reshape(-1, b).sum(1, dtype=np.int64))
    del per_symbol
    for b in BLOCKS:
        bb = np.concatenate(sums[b])
        tail = 0
        if q.size % b:  # a short last block: its own 32-bit offset, not in the per-block field
            bb, tail = bb[:-1], 32
        r[f"index{b}_bits"], r[f"index{b}_escapes"] = index_bits(bb)
        r[f"index{b}_bits"] += tail
        r[f"index{b}_block_bits_range"] = int(bb.max() - bb.min())
        r[f"index{b}_fixed_bits"], r[f"index{b}_fixed_width"] = index_bits_fixed(bb)
        r[f"index{b}_fixed_bits"] += tail
        r[f"index{b}_best_bits"] = min(r[f"index{b}_bits"], r[f"index{b}_fixed_bits"])
    del sums
    for k in STORED_BITS[kind]:
        if k != "q":
            r[f"{k}_entropy_bits"], r[f"{k}_huffman_bits"] = field_code(f[k])
            r[f"{k}_best_bits"] = min(r[f"{k}_huffman_bits"], STORED_BITS[kind][k] * f[k].size)
    if verify_it:
        r["verified_lossless"] = verify(q, lq)
    return r


def summarize(rows):
    """Totals per quantization type and for all tensors: bits per weight of each part, and
    the coded total for each block size (idx8 index, and the better of the two indexes)."""
    summary = {}
    for kind in [*kquants.BYTES, "all"]:
        rs = [r for r in rows if kind in ("all", r["type"])]
        if not rs:
            continue
        keys = {k for r in rs for k in r if k.endswith("_bits") or k == "weights"}
        tot = {k: sum(r.get(k, 0) for r in rs) for k in keys}
        w = tot["weights"]
        fields = [(r, k) for r in rs for k in STORED_BITS[r["type"]] if k != "q"]  # metadata fields only
        meta = sum(r[f"{k}_best_bits"] for r, k in fields)
        meta_h = sum(r[f"{k}_entropy_bits"] for r, k in fields)
        s = {"tensors": len(rs), "weights": w, "stored_bits_per_weight": tot["stored_bits"] / w}
        s["q_entropy_bits_per_weight"] = tot["q_entropy_bits"] / w
        s["q_huffman_bits_per_weight"] = tot["q_huffman_bits"] / w
        s["metadata_stored_bits_per_weight"] = (
            tot["stored_bits"] - sum(r["weights"] * STORED_BITS[r["type"]]["q"] for r in rs)
        ) / w
        s["metadata_entropy_bits_per_weight"] = meta_h / w
        s["metadata_coded_bits_per_weight"] = meta / w
        for b in BLOCKS:
            s[f"index{b}_bits_per_weight"] = tot[f"index{b}_bits"] / w
            s[f"index{b}_escapes"] = sum(r[f"index{b}_escapes"] for r in rs)
            s[f"index{b}_tensors_with_escapes"] = sum(r[f"index{b}_escapes"] > 0 for r in rs)
            s[f"index{b}_fixed_bits_per_weight"] = tot[f"index{b}_fixed_bits"] / w
            s[f"index{b}_fixed_width_max"] = max(r[f"index{b}_fixed_width"] for r in rs)
            best = tot["q_huffman_bits"] + tot[f"index{b}_best_bits"] + meta
            s[f"total_best{b}_bits_per_weight"] = best / w
            s[f"total_best{b}_bytes"] = math.ceil(best / 8)
            coded = tot["q_huffman_bits"] + tot[f"index{b}_bits"] + meta
            s[f"total_index{b}_bits_per_weight"] = coded / w
            s[f"total_index{b}_over_stored"] = coded / tot["stored_bits"]
            s[f"total_index{b}_bytes"] = math.ceil(coded / 8)
        s["stored_bytes"] = tot["stored_bits"] // 8
        for k, v in tot.items():
            if k.endswith("_bits") and not k.startswith(("q_", "index", "stored")):
                s[f"{k}_per_weight"] = v / w
        summary[kind] = s
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", nargs="*", default=[])
    a = ap.parse_args()
    g = gguf_read.read(a.gguf)
    t0 = time.time()
    rows = []
    for t in g["tensors"]:
        kind = t["type_name"]
        if kind not in kquants.BYTES:
            continue
        raw, f = kquants.read_tensor(a.gguf, t)
        del raw
        r = {"name": t["name"], "type": kind, **measure(kind, f, t["name"] in a.verify)}
        del f
        assert r["stored_bits"] == 8 * t["nbytes"], t["name"]  # every stored bit is in a field
        rows.append(r)
        w = r["weights"]
        meta = " ".join(f"{k} {r[f'{k}_best_bits'] / w:.4f}" for k in STORED_BITS[kind] if k != "q")
        print(
            f"{t['name']:28s} {kind} {w:>12,d}  H(q) {r['q_entropy_bits'] / w:.3f} huff {r['q_huffman_bits'] / w:.3f}"
            f"  idx64 {r['index64_bits'] / w:.4f} esc {r['index64_escapes']}"
            f"  idx256 {r['index256_bits'] / w:.4f} esc {r['index256_escapes']}  {meta}"
            + (f"  verified {r['verified_lossless']}" if "verified_lossless" in r else ""),
            flush=True,
        )
    summary = {"file": a.gguf.split("/")[-1], **summarize(rows)}
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "tensors": rows}, f, indent=1)


if __name__ == "__main__":
    main()
