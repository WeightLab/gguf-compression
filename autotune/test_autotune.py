"""Checks of autotune's choice rules with a fake llama-bench (no GPU). pytest, or python3 autotune/test_autotune.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import autotune as t


class FakeRunner:
    """bench() returns rates from a table keyed by the switch values in the environment; repeats of a setting can differ."""

    def __init__(self, table, repeat_factor=1.0):
        self.table, self.repeat_factor, self.seen, self.alerts = (
            table,
            repeat_factor,
            {},
            [],
        )

    def bench(self, tag, model, env, args, reps=3, bin_dir=None):
        key = tuple(
            sorted(
                (k, v)
                for k, v in env.items()
                if k.startswith(("LLAMA_BF16", "GQZ", "LLAMA_MMVQ"))
            )
        )
        rate = self.table.get(key, 100.0)
        n = self.seen.get(key, 0)
        self.seen[key] = n + 1
        if isinstance(rate, list):  # one rate per process, in order
            rate = rate[n % len(rate)]
        elif n:
            rate *= self.repeat_factor
        test = "pp" if "512" in args else "tg"
        return {(test, 0): [rate] * 3}


FACTS = {"n_expert": 0, "types": {"BF16": 1}, "gqa": 0, "n_ctx_train": 512, "size": 1}


def only(knob):
    keep = [k for k in t.KNOBS if k[0] == knob]
    assert keep, knob
    t.KNOBS[:] = keep


def run(table, repeat=1.0):
    r = FakeRunner(table, repeat)
    chosen, notes = t.tune(r, "m", FACTS, False, ["-ngl", "99"], {})
    return chosen, notes


ALL = list(t.KNOBS)


def tune_fails():
    fails = 0
    # a real gain of 30% with a quiet measure: taken
    t.KNOBS[:] = ALL
    only("LLAMA_BF16_MMV")
    chosen, _ = run({(("LLAMA_BF16_MMV", "0"),): 130.0})
    fails += chosen.get("LLAMA_BF16_MMV") != "0"
    # a 4% "gain" when the default itself moves by 5% between two runs (here slower the second time): refused
    chosen, notes = run({(("LLAMA_BF16_MMV", "0"),): 104.0}, repeat=0.95)
    fails += "LLAMA_BF16_MMV" in chosen
    # the same 4% with a quiet measure: taken (over the 2% floor)
    chosen, _ = run({(("LLAMA_BF16_MMV", "0"),): 104.0})
    fails += chosen.get("LLAMA_BF16_MMV") != "0"
    # two process modes (section 87, gemma-2-2b-it Q4_K_M: the default at 40.1 and 37.3 in two processes), the switch's
    # value also slow in some processes: the best process counts, so its 10% gain over the default's fast mode is taken
    # (with medians of processes it would be 1%)
    t.KNOBS[:] = ALL
    only("LLAMA_BF16_MMV")
    chosen, _ = run(
        {
            (): [40.1, 40.1, 37.3],
            (("LLAMA_BF16_MMV", "1"),): 40.0,
            (("LLAMA_BF16_MMV", "0"),): [44.1, 40.5, 40.5],
        }
    )
    fails += chosen.get("LLAMA_BF16_MMV") != "0"
    # ties (section 88, RTX A5000, gemma-2-2b-it Q4_K_M, two runs): 1x4 and 2x2 within 0.1 % of each other; the first in
    # KNOBS' order is taken in both runs (the second run had taken 2x2, then 1x4)
    V = ["-", "1x4", "1x2", "2x2", "4x1"]
    run1 = {
        "-": [229.47, 231.95, 231.12],
        "1x4": [239.35, 239.00, 238.81],
        "1x2": [232.87, 231.94, 232.29],
        "2x2": [239.40, 239.39, 239.09],
        "4x1": [231.70, 229.21, 231.20],
    }
    run2 = {
        "-": [231.97, 226.14, 232.77],
        "1x4": [239.68, 231.75, 239.34],
        "1x2": [232.13, 230.41, 232.36],
        "2x2": [239.30, 238.95, 237.51],
        "4x1": [228.81, 232.44, 230.01],
    }
    fails += t.choose(run1, V)[0] != "1x4" or t.choose(run2, V)[0] != "1x4"
    # a gain that does not hold when measured again in new processes is dropped
    t.KNOBS[:] = ALL
    only("LLAMA_BF16_MMV")
    chosen, _ = run(
        {(("LLAMA_BF16_MMV", "0"),): [110.0, 110.0, 110.0, 100.0, 100.0, 100.0]}
    )
    fails += "LLAMA_BF16_MMV" in chosen
    # warps x rows switches: tried on a file with one of their types, skipped on a BF16 file
    t.KNOBS[:] = ALL
    only("LLAMA_MMVQ_PLAIN")
    r = FakeRunner({(("LLAMA_MMVQ_PLAIN", "1x4"),): 110.0})
    q4k = {**FACTS, "types": {"Q4_K": 1, "F32": 1}}
    chosen, mnotes = t.tune(r, "m", q4k, False, ["-ngl", "99"], {})
    fails += chosen.get("LLAMA_MMVQ_PLAIN") != "1x4"
    chosen, mnotes = t.tune(FakeRunner({}), "m", FACTS, False, ["-ngl", "99"], {})
    fails += bool(mnotes) or "LLAMA_MMVQ_PLAIN" in chosen
    t.KNOBS[:] = ALL
    print("tune rules:", "FAIL" if fails else "ok", notes[0])
    return fails


# KV suggestions (numbers shaped like section 85's Qwen3-1.7B on the GTX 1050 Ti): q4_0 K too lossy, q8_0-q4_0 smaller
# but slower at depth, q8_0-q8_0 as fast as f16
F16, Q8, Q8Q4, Q4 = ("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")


def kv_rows(**over):
    rows = {
        F16: {"mib": 448.0, "kld": 0.0, "deep": 1.0, "compiled": True},
        Q8: {"mib": 238.0, "kld": 0.0024, "deep": 0.99, "compiled": True},
        Q8Q4: {"mib": 182.0, "kld": 0.0083, "deep": 0.91, "compiled": True},
        Q4: {"mib": 126.0, "kld": 0.35, "deep": 1.02, "compiled": True},
    }
    for kv, d in over.items():
        rows[{"q8": Q8, "q8q4": Q8Q4, "q4": Q4}[kv]].update(d)
    return rows


def kv_fails_count():
    kv_fails = 0
    kv_fails += t.kv_choose(kv_rows()) != (Q8, Q8Q4)
    # the pair not compiled (flash attention converts to f16): never suggested
    kv_fails += t.kv_choose(kv_rows(q8q4={"compiled": False})) != (Q8, Q8)
    # a family where 4-bit K holds (gemma-2 in section 85): the smallest, as fast, is suggested
    kv_fails += t.kv_choose(kv_rows(q4={"kld": 0.005})) != (Q4, Q4)
    # nothing under the KLD threshold: no suggestion
    kv_fails += t.kv_choose(kv_rows(q8={"kld": 0.02}, q8q4={"kld": 0.03})) != (
        None,
        None,
    )
    # cache size from the header: Qwen3-1.7B (28 layers, 8 KV heads of 128) at 4096 tokens, by hand:
    # 28 x 8 x (128 x 2 + 128 x 2) bytes x 4096 = 448 MiB in f16; (128 x 34/32 + 128 x 18/32) bytes gives 182 MiB for q8_0-q4_0
    QWEN3 = {"n_layer": 28, "kv_heads": 8, "key_len": 128, "value_len": 128}
    kv_fails += t.kv_mib(QWEN3, "f16", "f16", 4096) != 448.0
    kv_fails += t.kv_mib(QWEN3, "q8_0", "q4_0", 4096) != 182.0
    kv_fails += t.kv_mib({**QWEN3, "kv_heads": 0}, "f16", "f16", 4096) is not None
    print("kv rules:", "FAIL" if kv_fails else "ok")
    return kv_fails


# stderr of a LLAMA_IDX8_CHECK run on an x3 file, in the patch's formats (gqz_stream.patch: fused_check, x3_cols_check)
CHECK_ERR = """LLAMA_IDX8_CHECK=1 seen
X3_DECODE_CHECK blk.0.ffn_up.weight: 1048576 weights, 5 wrong
IDX8_CHECK blk.0.ffn_up.weight variant 16 base 0 T 256 grid 40: 1048576 weights, 0 wrong, 2 zero signs, 0 flushed; first wrong row 0 col 0
X3_COLS_CHECK blk.0.ffn_up.weight nc 8: 1048576 weights, 3 wrong
IDX8_CHECK blk.1.ffn_up.weight: no device memory
"""


def check_fails():
    """gpu_check's counts: the x3 decoder and product lines count (until 2026-11-13 only IDX8_CHECK lines did: 0 wrong
    here), a check that could not run is counted apart, a line that names the switch is not a check. Mutants
    (2026-11-13), each fails test_check_counts: the old pattern ("IDX8_CHECK" in the line); no-memory lines counted
    as checks."""
    got = t.check_counts(CHECK_ERR)
    print("check counts:", got)
    return int(got != (3, 8, 1))


class KvRunner:
    """run() and bench() for kv_cache: records the commands, every bench at 100 tokens/s, KLD 0.001 (so the smallest cache is suggested)."""

    def __init__(self, out):
        self.out, self.alerts, self.last_err, self.cmds = out, [], "", []

    def run(self, tag, cmd, env=None, timeout=3600, parse=None):
        self.cmds.append((tag, cmd))
        kl = "--kl-divergence" in cmd
        return (
            0,
            "",
            "Mean    KLD:   0.001000 ±   0.000100\nSame top p:  97.000 ±  0.100 %\n"
            if kl
            else "",
        )

    def bench(self, tag, model, env, args, reps=3, bin_dir=None):
        self.cmds.append((tag, args))
        return {("tg", 0): [100.0], ("tg", 384): [100.0]}


def kv_runs_fails(tmp):
    """kv_cache writes the f16 base once (kv_kld_base) and runs one KLD per other type; until 2026-11-13 f16 ran a
    second perplexity that wrote the base again. Mutant (2026-11-13): that second f16 run put back; fails
    test_kv_runs."""
    import argparse

    a = argparse.Namespace(
        bin="b", text="x.txt", kv_ctx=512, kv_chunks=1, kv_depth=8192
    )
    f = {
        "n_ctx_train": 512,
        "n_layer": 2,
        "kv_heads": 2,
        "key_len": 64,
        "value_len": 64,
    }
    r = KvRunner(Path(tmp))
    _rep, fast, _small = t.kv_cache(r, a, "m.gguf", f, ["-ngl", "99"], {})
    ppl = [(tag, c) for tag, c in r.cmds if tag.startswith("kv_kld")]
    writes = [tag for tag, c in ppl if "--kl-divergence" not in c]
    print("kv runs:", [tag for tag, _ in ppl], "fast:", fast)
    return int(
        writes != ["kv_kld_base"]
        or len(ppl) != len(t.KV_TYPES)
        or fast != ("q4_0", "q4_0")
    )


def test_tune_rules():
    """Mutant (2026-11-13): choose() needs MIN_GAIN only (noise ignored); fails here."""
    assert tune_fails() == 0


def test_kv_rules():
    assert kv_fails_count() == 0


def test_check_counts():
    assert check_fails() == 0


def test_kv_runs(tmp_path):
    assert kv_runs_fails(tmp_path) == 0


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        n = tune_fails() + kv_fails_count() + check_fails() + kv_runs_fails(d)
    sys.exit(1 if n else 0)
