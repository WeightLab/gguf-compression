"""A coding of ternary tensors that uses the uneven rows (RESULTS section 24): per tensor, rows sorted into K classes
by their share of zeros (equal-count quantiles), one Huffman code of 5-trit groups per class (groups taken along each
row, a row's last group padded with zeros), every bit counted: the coded groups, one code-length table per class
(243 x 5 bits), the class of every row (ceil(log2 K) bits), and with --dead also a flag per row (1 bit) that removes
rows holding only zeros from the coding. K = 1 without --dead is section 6's code on groups that do not cross rows.
No index is counted (the same for every K, section 6's: about 0.02 bits per weight at 256 groups per block).

    python ternary_rowclass.py FILE --out results/ternary2/rowclass_NAME.json
"""

import argparse
import json
import math

import numpy as np

import ternary_rows as tr
from kq_measure import huffman_lengths

KS = (1, 2, 4, 8, 16)
GROUP = 5
POW = 3 ** np.arange(GROUP)


def groups_of(rows):
    """5-trit groups along each row of rows [r, c] (codes 0..2), the last group of a row padded with code 1 (zero)."""
    r, c = rows.shape
    pad = -c % GROUP
    if pad:
        rows = np.concatenate([rows, np.ones((r, pad), rows.dtype)], 1)
    return (rows.reshape(r, -1, GROUP).astype(np.int64) * POW).sum(2)


def huffman_bits(counts):
    nz = counts > 0
    if nz.sum() <= 1:
        return int(counts.sum())  # one symbol: one bit each
    lengths = huffman_lengths(counts)
    return int((counts * lengths).sum())


def tensor_bits(q, K, dead):
    """Total bits for tensor q [rows, cols] with K classes (and dead-row flags)."""
    rows, cols = q.shape
    z = (q == 1).sum(1) / cols
    bits = 0
    keep = np.ones(rows, bool)
    if dead:
        keep = z < 1.0
        bits += rows  # one flag per row
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return bits
    order = idx[np.argsort(z[idx], kind="stable")]
    classes = np.array_split(order, min(K, idx.size))
    bits += idx.size * math.ceil(math.log2(len(classes))) if len(classes) > 1 else 0
    for cl in classes:
        g = groups_of(q[np.sort(cl)])
        bits += huffman_bits(np.bincount(g.ravel(), minlength=243)) + 243 * 5
    return bits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tot = {f"K{k}{'_dead' if d else ''}": 0 for k in KS for d in (False, True)}
    n = 0
    for _, q in tr.tensors(a.path):
        n += q.size
        for k in KS:
            for d in (False, True):
                tot[f"K{k}{'_dead' if d else ''}"] += tensor_bits(q, k, d)
    res = {key: v / n for key, v in tot.items()}
    res["weights"] = n
    print(json.dumps(res, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
