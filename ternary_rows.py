"""How uneven the trits of a ternary tensor are along its rows and columns (RESULTS section 24): per tensor, the
spread of the share of zeros across rows and across columns against a binomial with the tensor's share, and the
entropy of the trits when each row (or column) has its own distribution, against one distribution per tensor (the
plug-in entropy of a row of n trits is biased low by about (3 - 1) / (2 n ln 2) bits, reported). Reads TQ2_0 GGUF
tensors (ne0 = columns, contiguous) or packed safetensors (ternary_safetensors.unpack).

    python ternary_rows.py FILE --out results/ternary2/rows_NAME.json
"""

import argparse
import json
import math

import numpy as np

import gguf_read
import kquants
import ternary_safetensors as ts


def entropy_rows(counts):
    """Sum over rows of n_row * H(row), in bits; counts [rows, 3]."""
    n = counts.sum(1, keepdims=True)
    p = np.where(counts > 0, counts / n, 1.0)
    return float(-(counts * np.log2(p)).sum())


def measure(q):
    """q: [rows, cols] codes 0, 1, 2."""
    rows, cols = q.shape
    cr = np.stack([(q == k).sum(1) for k in range(3)], 1)
    cc = np.stack([(q == k).sum(0) for k in range(3)], 1)
    tot = cr.sum(0)
    n = q.size
    p0 = tot[1] / n
    h_tensor = entropy_rows(tot[None, :])
    return {
        "rows": rows,
        "cols": cols,
        "zeros": float(p0),
        "row_zero_sd": float((cr[:, 1] / cols).std()),
        "row_zero_sd_binomial": math.sqrt(p0 * (1 - p0) / cols),
        "col_zero_sd": float((cc[:, 1] / rows).std()),
        "col_zero_sd_binomial": math.sqrt(p0 * (1 - p0) / rows),
        "h_tensor_bits": h_tensor,
        "h_per_row_bits": entropy_rows(cr),
        "h_per_col_bits": entropy_rows(cc),
        "bias_per_row_bits": rows * 2 / (2 * math.log(2)),  # (3 - 1) / (2 n ln 2) per trit, n = cols: total rows / ln 2
        "bias_per_col_bits": cols * 2 / (2 * math.log(2)),
        "rows_all_zero": int((cr[:, 1] == cols).sum()),
        "cols_all_zero": int((cc[:, 1] == rows).sum()),
    }


def tensors(path):
    if path.endswith(".gguf"):
        g = gguf_read.read(path)
        for t in g["tensors"]:
            if t["type_name"] == "TQ2_0":
                _, f = kquants.read_tensor(path, t)
                yield t["name"], f["q"].reshape(t["dims"][1], t["dims"][0])
    else:
        h, base = ts.header(path)
        mm = np.memmap(path, np.uint8, "r")
        for name in sorted(k for k, v in h.items() if v["dtype"] == "U8"):
            s, e = h[name]["data_offsets"]
            yield ts.gguf_name(name), ts.unpack(np.asarray(mm[base + s : base + e]).reshape(h[name]["shape"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = []
    for name, q in tensors(a.path):
        r = {"name": name, **measure(q)}
        out.append(r)
    n = sum(r["rows"] * r["cols"] for r in out)
    s = {
        k: sum(r[k] for r in out) / n
        for k in ("h_tensor_bits", "h_per_row_bits", "h_per_col_bits", "bias_per_row_bits", "bias_per_col_bits")
    }
    s["row_sd_over_binomial_median"] = float(np.median([r["row_zero_sd"] / r["row_zero_sd_binomial"] for r in out]))
    s["col_sd_over_binomial_median"] = float(np.median([r["col_zero_sd"] / r["col_zero_sd_binomial"] for r in out]))
    s["rows_all_zero"] = sum(r["rows_all_zero"] for r in out)
    s["cols_all_zero"] = sum(r["cols_all_zero"] for r in out)
    s["weights"] = n
    print(json.dumps(s, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": s, "tensors": out}, f, indent=1)


if __name__ == "__main__":
    main()
