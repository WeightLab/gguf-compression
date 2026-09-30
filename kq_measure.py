"""How much smaller can Q4_K, Q5_K, Q6_K and IQ4_XS tensors get losslessly? The k-quant counterpart of
q8_measure.py, with the same coding, per tensor:

- q (6 or 4 bits): entropy; a Huffman code (lengths limited to 32 bits), table counted as
  5 bits per symbol of the alphabet; an idx8-style index over q with B symbols per block
  (8 bits of length each as (length - shortest), 255 = escape at 64 bits, a 32-bit
  offset per 32 blocks), for B = 64 (as in idx8) and B = 256 (one k-quant block);
- each metadata field (Q6_K: int8 scales, FP16 d; Q4_K and Q5_K: 6-bit scales and mins,
  FP16 d and dmin; IQ4_XS: 6-bit scales, FP16 d): entropy and a Huffman code with its table (integer fields: 5 bits per alphabet
  symbol; FP16 fields: 16 + 5 bits per distinct value); a field is kept raw when that is
  smaller (flag bit not counted). Metadata has no index of its own:
  a decoder has to find it too (for example stored with each block of q), not counted.

Losslessness: for the tensors named in --verify, q is encoded and every 64-symbol block
decoded from its index entry alone (q8_measure.verify). That the fields hold every bit of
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
    "Q6_K": {"q": 6, "scales": 8, "d": 16},
    "Q4_K": {"q": 4, "scales": 6, "mins": 6, "d": 16, "dmin": 16},
    "Q5_K": {"q": 5, "scales": 6, "mins": 6, "d": 16, "dmin": 16},
    "IQ4_XS": {"q": 4, "scales": 6, "d": 16},
}
ALPHABET = {"Q6_K": 64, "Q5_K": 32, "Q4_K": 16, "IQ4_XS": 16}
BLOCKS = (64, 256)


def index_bits(block_bits):
    """Size of an idx8-style index for these per-block bit lengths, and its escapes."""
    nb = len(block_bits)
    esc = int((block_bits - block_bits.min() >= 255).sum())
    return nb * 8 + math.ceil(nb / SUPER) * 32 + esc * 64, esc


def field_code(values):
    """(entropy bits, Huffman bits including table) for one metadata field."""
    if values.dtype == np.float16:
        c = np.bincount(values.view(np.uint16).reshape(-1), minlength=65536)
        table = 21 * int((c > 0).sum())
    else:
        c = np.bincount(values.view(np.uint8).reshape(-1), minlength=256)
        table = 5 * (256 if values.dtype == np.int8 else 64)
    lengths = huffman_lengths(c)
    return entropy(c) * c.sum(), int((c * lengths).sum()) + table


def measure(kind, f, verify_it):
    q = f["q"].reshape(-1)
    n = q.size
    cq = np.bincount(q, minlength=ALPHABET[kind])
    lq = huffman_lengths(cq)
    r = {
        "weights": n,
        "stored_bits": sum(STORED_BITS[kind][k] * f[k].size for k in STORED_BITS[kind]),
        "q_entropy_bits": entropy(cq) * n,
        "q_huffman_bits": int((cq * lq).sum()) + 5 * ALPHABET[kind],
        "q_max_code_length": int(lq.max()),
    }
    per_symbol = lq.astype(np.uint8)[q]
    for b in BLOCKS:
        bb = per_symbol.reshape(-1, b).sum(1, dtype=np.int64)
        r[f"index{b}_bits"], r[f"index{b}_escapes"] = index_bits(bb)
        r[f"index{b}_block_bits_range"] = int(bb.max() - bb.min())
    del per_symbol
    for k in STORED_BITS[kind]:
        if k != "q":
            r[f"{k}_entropy_bits"], r[f"{k}_huffman_bits"] = field_code(f[k])
            r[f"{k}_best_bits"] = min(r[f"{k}_huffman_bits"], STORED_BITS[kind][k] * f[k].size)
    if verify_it:
        r["verified_lossless"] = verify(q, lq)
    return r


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
        _, f = kquants.read_tensor(a.gguf, t)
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
    summary = {"file": a.gguf.split("/")[-1], "seconds": None}
    for kind in [*kquants.BYTES, "all"]:
        rs = [r for r in rows if kind in ("all", r["type"])]
        if not rs:
            continue
        keys = {k for r in rs for k in r if k.endswith("_bits") or k == "weights"}
        tot = {k: sum(r.get(k, 0) for r in rs) for k in keys}
        w = tot["weights"]
        meta = sum(v for k, v in tot.items() if k.endswith("_best_bits"))
        meta_h = sum(v for k, v in tot.items() if k.endswith("_entropy_bits") and not k.startswith("q_"))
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
            coded = tot["q_huffman_bits"] + tot[f"index{b}_bits"] + meta
            s[f"total_index{b}_bits_per_weight"] = coded / w
            s[f"total_index{b}_over_stored"] = coded / tot["stored_bits"]
            s[f"total_index{b}_bytes"] = math.ceil(coded / 8)
        s["stored_bytes"] = tot["stored_bits"] // 8
        for k, v in tot.items():
            if k.endswith("_bits") and not k.startswith(("q_", "index", "stored")):
                s[f"{k}_per_weight"] = v / w
        summary[kind] = s
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "tensors": rows}, f, indent=1)


if __name__ == "__main__":
    main()
