"""Checks of autotune's choice rules with a fake llama-bench (no GPU). python3 autotune/test_autotune.py"""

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
                (k, v) for k, v in env.items() if k.startswith(("LLAMA_BF16", "GQZ"))
            )
        )
        rate = self.table.get(key, 100.0)
        n = self.seen.get(key, 0)
        self.seen[key] = n + 1
        if n:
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
print("tune rules:", "FAIL" if fails else "ok", notes[0])
sys.exit(1 if fails else 0)
