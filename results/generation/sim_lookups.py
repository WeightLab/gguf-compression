"""How many table lookups the fused idx8 kernel needs per weight, on the real exponents of a BF16 or F16 .gguf, for table forms not built yet.
A code is Huffman over the tensor's own exponent histogram, as gguf idx8 stores it (exact lengths may differ by a bit near the rare end).
Reports, per form: symbols per lookup; share of slow lookups (first code longer than the window); and the warp's cost: per group of `g` weights,
the most lookups any of the 32 threads needs, which is what a warp pays while its threads diverge.

    python3 sim_lookups.py model-bf16.gguf [warps] [window:symbols,...]

Standard library only. Estimates of a model, not timings.
"""

import heapq
import struct
import sys
from array import array


def read_gguf_index(path):
    with open(path, "rb") as f:

        def u(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack("<" + fmt, f.read(n))[0]

        def s():
            n = u("Q")
            return f.read(n).decode("utf-8", "replace")

        def skip(t):
            sizes = {
                0: 1,
                1: 1,
                2: 2,
                3: 2,
                4: 4,
                5: 4,
                6: 4,
                7: 1,
                10: 8,
                11: 8,
                12: 8,
            }
            if t in sizes:
                f.seek(sizes[t], 1)
            elif t == 8:
                s()
            elif t == 9:
                et, n = u("I"), u("Q")
                if et == 8:
                    for _ in range(n):
                        s()
                else:
                    f.seek(sizes[et] * n, 1)
            else:
                raise ValueError(t)

        assert f.read(4) == b"GGUF"
        u("I")
        nt, nkv = u("Q"), u("Q")
        align = 32
        for _ in range(nkv):
            k = s()
            t = u("I")
            if k == "general.alignment":
                align = u("I")
            else:
                skip(t)
        ts = []
        for _ in range(nt):
            name = s()
            nd = u("I")
            dims = [u("Q") for _ in range(nd)]
            ty = u("I")
            ts.append((name, dims, ty, u("Q")))
        base = (f.tell() + align - 1) // align * align
    return ts, base


def huffman(hist):
    h = [(c, i, (s,)) for i, (s, c) in enumerate(hist.items()) if c]
    heapq.heapify(h)
    ln = {s: 0 for s in hist if hist[s]}
    if len(h) == 1:
        ln[h[0][2][0]] = 1
    i = len(h)
    while len(h) > 1:
        a, b = heapq.heappop(h), heapq.heappop(h)
        for s in a[2] + b[2]:
            ln[s] += 1
        heapq.heappush(h, (a[0] + b[0], i, a[2] + b[2]))
        i += 1
    return ln


def lookups(seq, ln, window, ms, in_range=None):
    """Greedy entries over one thread's symbols: list of symbols taken by each lookup; a 0 means a slow single symbol."""
    out = []
    i, n = 0, len(seq)
    while i < n:
        used = 0
        k = 0
        while i + k < n and k < ms:
            s = seq[i + k]
            if used + ln[s] > window or (in_range and not in_range(s)):
                break
            used += ln[s]
            k += 1
        if k == 0:
            out.append(0)
            i += 1
        else:
            out.append(k)
            i += k
    return out


def warp_cost(threads, ln, window, ms, g, in_range=None):
    """A warp's iterations: per group of g weights, the most lookups any thread needs to have g symbols, carrying its surplus."""
    tl = [lookups(t, ln, window, ms, in_range) for t in threads]
    pos = [0] * len(threads)
    have = [0] * len(threads)
    total = 0
    n = len(threads[0])
    for _ in range(n // g):
        most = 0
        for t in range(len(threads)):
            c = 0
            while have[t] < g and pos[t] < len(tl[t]):
                have[t] += max(tl[t][pos[t]], 1)
                pos[t] += 1
                c += 1
            have[t] -= g
            most = max(most, c)
        total += most
    return total / (n * len(threads)) * len(threads), sum(len(x) for x in tl) / (
        n * len(threads)
    )


def main():
    path = sys.argv[1]
    warps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    ts, base = read_gguf_index(path)
    print(
        f"# {path.split('/')[-1]}; {warps} warps of 32 threads, 64 weights each, per tensor; estimates from a model of the kernel"
    )
    custom = [f.split(":") for f in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
    forms = [(f"window {w}, {m} symbols", int(w), int(m)) for w, m in custom] or [
        ("window 12, 3 symbols (now)", 12, 3),
        ("window 12, 4 symbols", 12, 4),
        ("window 12, 5 symbols", 12, 5),
        ("window 11, 4 symbols", 11, 4),
        ("window 10, 4 symbols", 10, 4),
    ]
    picks = [
        t
        for t in ts
        if t[0]
        in (
            "blk.0.attn_q.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.8.mlp.gate_proj.weight",
        )
        or t[0].endswith("blk.8.ffn_gate.weight")
    ]
    with open(path, "rb") as f:
        for name, dims, ty, off in picks:
            assert ty in (1, 30), (name, ty)
            n = dims[0] * dims[1]
            f.seek(base + off)
            a = array("H")
            a.frombytes(f.read(n * 2))
            # F16 as idx8 stores it: 5 exponent bits above the 3 low mantissa bits
            exp = [
                (x >> 7) & 0xFF if ty == 30 else ((x >> 7) & 0xF8) | (x & 7) for x in a
            ]
            hist = {}
            for e in exp:
                hist[e] = hist.get(e, 0) + 1
            ln = huffman(hist)
            bits = sum(hist[s] * ln[s] for s in hist) / n
            print(
                f"{name}: {dims[0]}x{dims[1]}, {len(hist)} distinct, {bits:.3f} bits, longest code {max(ln.values())}"
            )
            top = sorted(hist.values(), reverse=True)
            in64 = max(sum(hist.get(b + i, 0) for i in range(64)) for b in range(193))
            print(
                f"  top symbol share {top[0] / n:.4f}; best range of 64 values holds {in64 / n:.6f}"
            )
            step = max(1, (n // 64) // (warps * 32))
            threads = [
                [exp[(w * 32 * step + t) * 64 + i] for i in range(64)]
                for w in range(warps)
                for t in range(32)
            ]
            groups = [threads[w * 32 : (w + 1) * 32] for w in range(warps)]
            for label, window, ms in forms:
                row = []
                for g in (4, 8, 16, 64):
                    c = l = 0.0
                    for th in groups:
                        a1, a2 = warp_cost(th, ln, window, ms, g)
                        c += a1
                        l += a2
                    row.append((g, c / warps, l / warps))
                all_l = [
                    x
                    for th in groups[: min(50, warps)]
                    for t in th
                    for x in lookups(t, ln, window, ms)
                ]
                slow = all_l.count(0) / len(all_l)
                per = sum(max(x, 1) for x in all_l) / len(all_l)
                txt = " ".join(f"g{g}:{c:.4f}" for g, c, _ in row)
                print(
                    f"  {label}: symbols per lookup {per:.3f}, slow {slow:.5f}, lookups/weight {row[0][2]:.4f}; warp iterations per weight {txt}"
                )


if __name__ == "__main__":
    main()
