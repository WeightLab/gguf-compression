"""Tensors for ternary_dot: the largest TQ2_0 tensor of a GGUF file, and the largest of the type whose name has the most
zeros in results (attn_q). Prints one line per tensor: name offset rows cols. Usage: pick.py FILE.gguf"""

import sys

import gguf_read as g

ts = [t for t in g.read(sys.argv[1])["tensors"] if t["type_name"] == "TQ2_0"]
big = max(ts, key=lambda t: t["nbytes"])
q = max((t for t in ts if "attn_q" in t["name"]), key=lambda t: t["nbytes"])
for t in (big, q):
    cols, rows = t["dims"]
    print(t["name"], t["abs_offset"], rows, cols)
