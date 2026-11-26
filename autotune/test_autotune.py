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


def test_kv_mib_mla():
    """MLA (deepseek2): one latent of kv_lora_rank + rope dims per token and layer, K type only. Mutant (2026-11-14):
    the MLA branch removed (heads x (key + value) counted): fails."""
    f = {
        "n_layer": 27,
        "kv_heads": 16,
        "key_len": 192,
        "value_len": 128,
        "kv_lora_rank": 512,
        "rope_dim": 64,
    }
    assert t.kv_mib(f, "f16", "f16", 2048) == round(27 * 576 * 2 * 2048 / 2**20, 1)
    assert t.kv_mib(f, "q8_0", "f16", 2048) == round(
        27 * 576 * 34 / 32 * 2048 / 2**20, 1
    )
    g = {"n_layer": 2, "kv_heads": 2, "key_len": 64, "value_len": 64}
    assert t.kv_mib(g, "f16", "f16", 1024) == round(
        2 * 2 * (64 * 2 + 64 * 2) * 1024 / 2**20, 1
    )


def test_kv_logged_mib():
    """llama.cpp's size lines (-lv 4), two for a sliding-window model, summed. Mutant: only the first line: fails."""
    one = "0.00.1 I llama_kv_cache: size =   19.12 MiB (   256 cells,  24 layers,  1/1 seqs), K (q8_0):    9.56 MiB\n"
    two = (
        one
        + "0.00.2 I llama_kv_cache: size =    4.00 MiB (   512 cells,  10 layers,  1/1 seqs), K (q8_0):  2.00 MiB\n"
    )
    assert (
        t.kv_logged_mib(one) == 19.12
        and t.kv_logged_mib(two) == 23.12
        and t.kv_logged_mib("nothing") is None
    )


class KvSizeRunner(KvRunner):
    """KvRunner whose perplexity runs log a cache size when given -lv 4: 40 MiB for f16, 10 for the others."""

    def run(self, tag, cmd, env=None, timeout=3600, parse=None):
        rc, out, err = super().run(tag, cmd, env, timeout, parse)
        if "-lv" in cmd:
            mib = 40.0 if tag == "kv_kld_base" else 10.0
            err += f"0.0 I llama_kv_cache: size = {mib:7.2f} MiB (  512 cells,   2 layers,  1/1 seqs)\n"
        return rc, out, err


def test_kv_cache_uses_logged_size(tmp_path):
    """The cache sizes in the report are llama.cpp's own when it logs them. Mutant: -lv 4 not passed: fails (the
    header estimate, 0.2 MiB here, is reported instead)."""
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
    rep, _fast, _small = t.kv_cache(
        KvSizeRunner(tmp_path), a, "m.gguf", f, ["-ngl", "99"], {}
    )
    text = "\n".join(rep)
    assert (
        "| f16 f16 | 40.0 (logged) |" in text
        and "| q4_0 q4_0 | 10.0 (logged) |" in text
    )


def test_gpu_vram_mib():
    """nvidia-smi's memory.total: read; [N/A] or no GPU: the default and an alert (it raised until 2026-11-14);
    several GPUs: the first and an alert. Mutant: the old int(split(",")[2]): fails on [N/A]."""
    al = []
    assert (
        t.gpu_vram_mib("NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", al) == 4096
        and al == []
    )
    assert t.gpu_vram_mib("GRID vGPU, 550.1, [N/A], 8.6", al) == 4096 and len(al) == 1
    assert (
        t.gpu_vram_mib("A, 1, 24564, 8.6\nB, 1, 8192, 8.6", al) == 24564
        and len(al) == 2
    )


def test_read_gguf_skips_arrays(tmp_path):
    """A key after a fixed-size array and after a string array is read right. Mutant: the seek counted in bytes of 1
    (n instead of n x size): fails."""
    import struct

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    kvs = [
        s("a.ints")
        + struct.pack("<I", 9)
        + struct.pack("<IQ", 5, 3)
        + struct.pack("<3I", 1, 2, 3),
        s("a.strs")
        + struct.pack("<I", 9)
        + struct.pack("<IQ", 8, 2)
        + s("x")
        + s("yz"),
        s("general.architecture") + struct.pack("<I", 8) + s("qwen2"),
        s("qwen2.block_count") + struct.pack("<I", 4) + struct.pack("<I", 48),
    ]
    p = tmp_path / "h.gguf"
    p.write_bytes(
        b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kvs)) + b"".join(kvs)
    )
    kv = t.read_gguf(p)["kv"]
    assert (
        kv["general.architecture"] == "qwen2"
        and kv["qwen2.block_count"] == 48
        and kv["a.ints"] is None
    )


def test_cli_knobs_split_only():
    """Command-line knobs (-t, --poll) are tried only when the model is split, and a gain keeps them. Mutant (2026-11-14):
    the "split" scope true for every placement: fails (tried at -ngl 99)."""

    class CliRunner(FakeRunner):
        def bench(self, tag, model, env, args, reps=3, bin_dir=None):
            self.seen.setdefault("envs", []).append(dict(env))
            rate = 130.0 if env.get("-t") == t.resolve(["cores-1"])[0] else 100.0
            return {("pp" if "512" in args else "tg", 0): [rate] * 3}

    try:
        only("-t")
        r = CliRunner({})
        chosen, _ = t.tune(r, "m", FACTS, False, ["-ngl", "20"], {})
        assert chosen.get("-t") == t.resolve(["cores-1"])[0]
        r = CliRunner({})
        chosen, _ = t.tune(r, "m", FACTS, False, ["-ngl", "99"], {})
        assert "-t" not in chosen and not r.seen.get("envs")
    finally:
        t.KNOBS[:] = ALL


def test_runner_puts_cli_keys_on_the_command(tmp_path):
    """Runner.run: "-" keys become arguments, the rest stay environment. Mutant: split_cli returning env unchanged:
    fails."""
    import argparse
    import json

    r = t.Runner(argparse.Namespace(out=str(tmp_path), bin=str(tmp_path)))
    rc, _o, _e = r.run("x", ["true"], {"-t": "3", "GGML_X": "1"})
    rec = json.loads((tmp_path / "runs.jsonl").read_text().splitlines()[-1])
    assert (
        rc == 0 and rec["cmd"] == ["true", "-t", "3"] and rec["env"] == {"GGML_X": "1"}
    )
    env, cmd = t.split_cli({"-t": "3", "--poll": "0", "GGML_X": "1"}, ["llama-bench"])
    assert env == {"GGML_X": "1"} and cmd == ["llama-bench", "--poll", "0", "-t", "3"]


def test_env_file():
    """best_<kind>.env: options on the arguments line (run_ce.sh reads it), env switches as lines."""
    text = t.env_file(
        "m.gguf",
        ["-ngl", "18"],
        {"-t": "3", "LLAMA_MMVQ_PLAIN": "1x4"},
        [("q4_0", "q4_0")],
    )
    lines = text.splitlines()
    assert lines[0] == "# m.gguf: llama.cpp arguments -ngl 18 -t 3"
    assert lines[1].endswith("-ctk q4_0 -ctv q4_0") and lines[2:] == [
        "LLAMA_MMVQ_PLAIN=1x4"
    ]


def test_placement_by_depth():
    """--place-depth: the layer count chosen by the rate at that depth. Here 20 layers is fastest at depth 0 and 18 at
    depth 4096. Mutant: the rate read at depth 0 whatever --place-depth: fails."""

    class DepthRunner:
        def __init__(self):
            self.alerts = []

        def bench(self, tag, model, env, args, reps=3, bin_dir=None):
            ngl = int(args[args.index("-ngl") + 1])
            d = int(args[args.index("-d") + 1]) if "-d" in args else 0
            rate = (
                (5.0 - abs(ngl - 20) * 0.2) if d == 0 else (3.0 - abs(ngl - 18) * 0.4)
            )
            return {("tg", d): [rate, rate]}

    f = {"size": 9e9, "n_layer": 48}
    args0, _e, _n = t.placement(DepthRunner(), "m", f, False, 4096, 0)
    argsd, _e, _n = t.placement(DepthRunner(), "m", f, False, 4096, 4096)
    assert args0 == ["-ngl", "20"] and argsd == ["-ngl", "18"]


def test_bench_fa_replaces_the_default(tmp_path):
    """Runner.bench with "-fa" in env: one -fa on the command, with that value (llama-bench runs every value of a
    repeated option). Mutant: the env's -fa left to split_cli (-fa 1 ... -fa 0 on the command): fails."""
    import argparse
    import json

    b = tmp_path / "llama-bench"
    b.write_text("#!/bin/sh\nexit 0\n")
    b.chmod(0o755)
    r = t.Runner(argparse.Namespace(out=str(tmp_path), bin=str(tmp_path)))
    r.bench("x", "m.gguf", {"-fa": "0", "GGML_X": "1"}, ["-ngl", "8"])
    r.bench("y", "m.gguf", {}, ["-ngl", "8"])
    recs = [json.loads(x) for x in (tmp_path / "runs.jsonl").read_text().splitlines()]
    c0, c1 = recs[0]["cmd"], recs[1]["cmd"]
    assert c0.count("-fa") == 1 and c0[c0.index("-fa") + 1] == "0"
    assert c1.count("-fa") == 1 and c1[c1.index("-fa") + 1] == "1"
    assert recs[0]["env"] == {"GGML_X": "1"}


def test_server_check_steps_down(tmp_path):
    """server_check: a placement whose server fails loses one GPU layer at a time until it holds (here 18 and 19 fail,
    as eqtime at 18 in section 93). Mutant: the first failure accepted (no step down): fails."""
    import argparse

    class ServeRunner:
        def __init__(self):
            self.alerts, self.seen = [], []

        def serve(self, tag, model, env, args, ctx, prompt, timeout=900):
            ngl = int(args[args.index("-ngl") + 1])
            self.seen.append((ngl, ctx, len(prompt)))
            return (True, "") if ngl <= 17 else (False, "exited 134 after the request")

    txt = tmp_path / "t.txt"
    txt.write_text("x" * 10000)
    a = argparse.Namespace(text=str(txt), server_ctx=4096)
    r = ServeRunner()
    args, notes = t.server_check(r, a, "m.gguf", ["-ngl", "19"], {})
    assert args == ["-ngl", "17"] and [s[0] for s in r.seen] == [19, 18, 17]
    assert r.seen[0][1:] == (4096, 4096) and len(r.alerts) == 2 and "17: ok" in notes[0]


FAKE_SERVER = r"""#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if os.environ.get("FAKE_CRASH") == "1":
            sys.stderr.write("CUDA error: out of memory\n"); sys.stderr.flush(); os._exit(134)
        body = json.dumps({"content": "ok"}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body); self.wfile.flush()
        if os.environ.get("FAKE_CRASH") == "2":
            os._exit(134)
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def test_runner_serve(tmp_path):
    """Runner.serve against a stand-in llama-server: it answers (True); it dies on the request as llama-server did
    with CUDA out of memory (False, logged); it answers and then dies (False). Mutant (2026-11-14): the process's state
    after the request not checked: fails on the third."""
    import argparse
    import json

    s = tmp_path / "llama-server"
    s.write_text(FAKE_SERVER)
    s.chmod(0o755)
    r = t.Runner(argparse.Namespace(out=str(tmp_path), bin=str(tmp_path)))
    ok, why = r.serve("good", "m.gguf", {}, ["-ngl", "17"], 4096, "def f(): pass", 60)
    assert ok and why == ""
    ok, why = r.serve(
        "bad", "m.gguf", {"FAKE_CRASH": "1"}, ["-ngl", "18"], 4096, "x", 60
    )
    assert not ok and why
    ok, why = r.serve(
        "late", "m.gguf", {"FAKE_CRASH": "2"}, ["-ngl", "18"], 4096, "x", 60
    )
    assert not ok and "after the request" in why
    recs = [json.loads(x) for x in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert [x["served"] for x in recs] == [True, False, False]
    assert (
        "-ngl" in recs[1]["cmd"]
        and recs[1]["cmd"][recs[1]["cmd"].index("-c") + 1] == "4096"
    )
    assert "out of memory" in next((tmp_path / "logs").glob("*_bad.err")).read_text()


class FaRunner:
    """bench(): -fa 0 generates `gain` times as fast at depth, same elsewhere; run(): KLD `kl` for the -fa off run."""

    def __init__(self, gain, kl):
        self.gain, self.kl, self.alerts, self.benches, self.runs = gain, kl, [], [], []

    def bench(self, tag, model, env, args, reps=3, bin_dir=None):
        self.benches.append((dict(env), list(args)))
        d = int(args[args.index("-d") + 1].split(",")[1])
        g = self.gain if env.get("-fa") == "0" else 1.0
        return {
            ("pp", 0): [100.0],
            ("tg", 0): [17.0],
            ("pp", d): [60.0],
            ("tg", d): [3.7 * g],
        }

    def run(self, tag, cmd, env=None, timeout=3600, parse=None):
        self.runs.append((tag, cmd))
        if "--kl-divergence" in cmd:
            return (
                0,
                f"Mean    KLD:   {self.kl:.6f} ±   0.000100\nSame top p:  98.000 ±  0.100 %\n",
                "",
            )
        return 0, "", ""


def test_fa_check(tmp_path):
    """fa_check suggests -fa 0 when it gains on generation at depth with a small KLD: 2.4x and KLD 0.001 (section 94's
    MoE) suggested; no gain, or a KLD over FA_KLD_MAX, not. -fa goes in env (bench puts it on the command), and the
    KLD run passes -fa off. Mutant: the KLD limit ignored: fails on the third case."""
    import argparse

    a = argparse.Namespace(
        bin="b", text="x.txt", kv_ctx=2048, kv_chunks=2, kv_depth=4096
    )
    f = {"n_ctx_train": 163840}
    base = tmp_path / "kv_base.kld"
    base.write_text("")
    r = FaRunner(2.4, 0.001)
    rep, sug = t.fa_check(r, a, "m.gguf", f, ["-ngl", "8"], {}, base)
    assert sug and "| tg at depth 4096 | 3.70 | 8.88 | 2.400 |" in rep
    assert {e.get("-fa") for e, _ in r.benches} == {"0", "1"}
    assert all("-fa" not in args for _, args in r.benches)
    kcmd = next(c for tag, c in r.runs if tag == "fa_kld_off")
    assert kcmd[kcmd.index("-fa") + 1] == "off" and not any(
        tag == "fa_kld_base" for tag, _ in r.runs
    )
    assert not t.fa_check(
        FaRunner(1.0, 0.001), a, "m.gguf", f, ["-ngl", "8"], {}, base
    )[1]
    assert not t.fa_check(FaRunner(2.4, 0.05), a, "m.gguf", f, ["-ngl", "8"], {}, base)[
        1
    ]
    base.unlink()
    r = FaRunner(2.4, 0.001)
    t.fa_check(r, a, "m.gguf", f, ["-ngl", "8"], {}, base)
    assert [tag for tag, _ in r.runs] == ["fa_kld_base", "fa_kld_off"]


def test_env_file_fa():
    """The flash attention suggestion as a comment, not on the arguments line. Mutant: fa_off ignored: fails."""
    text = t.env_file("m.gguf", ["-ngl", "8"], {}, [], True)
    lines = text.splitlines()
    assert lines[0] == "# m.gguf: llama.cpp arguments -ngl 8" and "-fa 0" in lines[1]
    assert "-fa" not in t.env_file("m.gguf", ["-ngl", "8"], {}, [], False)


def test_amd_gpu_csv_reads_amd_smi(monkeypatch):
    """amd-smi static output of an MI300X (2026-11-26) gives the nvidia-smi csv layout gpu_vram_mib reads."""
    out = {
        "--vram": "GPU: 0\n    VRAM:\n        TYPE: HBM\n        SIZE: 196288 MB\n",
        "--asic": "GPU: 0\n    ASIC:\n        MARKET_NAME: AMD Instinct MI300X VF\n        TARGET_GRAPHICS_VERSION: gfx942\n",
        "--driver": "GPU: 0\n    DRIVER:\n        NAME: amdgpu\n        VERSION: 7.1.3.31500000\n",
    }

    class P:
        def __init__(self, s):
            self.stdout = s

    monkeypatch.setattr(t.subprocess, "run", lambda cmd, **k: P(out[cmd[-1]]))
    alerts = []
    s = t.amd_gpu_csv(alerts)
    assert s == "AMD Instinct MI300X VF, 7.1.3.31500000, 196288, gfx942"
    assert t.gpu_vram_mib(s, alerts) == 196288 and not alerts


def test_amd_gpu_csv_missing_field_alerts(monkeypatch):
    class P:
        stdout = "GPU: 0\n"

    monkeypatch.setattr(t.subprocess, "run", lambda cmd, **k: P())
    alerts = []
    assert t.amd_gpu_csv(alerts) == "?" and alerts


def test_amd_skips_nvidia_only_switches():
    """On AMD (t.AMD set from the GPU query) the NVIDIA-only switches are not measured; on NVIDIA the same call measures
    them, so the test cannot pass with the switch absent from KNOBS (2026-11-26 review)."""
    facts = dict(FACTS, types={"Q4_K": 1})

    def mmvq_benched(amd):
        old_amd, old_knobs = t.AMD, list(t.KNOBS)
        try:
            t.AMD = amd
            only("LLAMA_MMVQ_PLAIN")
            r = FakeRunner({})
            t.tune(r, "m", facts, False, ["-ngl", "99"], {})
            return any(k for key in r.seen for k in key if k[0] == "LLAMA_MMVQ_PLAIN")
        finally:
            t.AMD, t.KNOBS[:] = old_amd, old_knobs

    assert mmvq_benched(False)
    assert not mmvq_benched(True)


def test_blocks_switch_is_tried_on_coded_files():
    """LLAMA_IDX8_BLOCKS (one tile per block, section 99) is a switch for coded files."""
    assert ("LLAMA_IDX8_BLOCKS", ["-", "0"], "coded", "tg") in t.KNOBS
