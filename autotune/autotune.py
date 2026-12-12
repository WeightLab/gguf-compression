"""Pick the fastest settings of our llama.cpp patch for one model on one GPU, check them, and write a report.

Every setting tried is an environment switch the patch already reads (see KNOBS); nothing is compiled. Steps:

1. conditions: GPU, driver, host memory, the model's GGUF header (read here, the model is not loaded);
2. placement: layers on the GPU (and pinned host memory or not) when the model does not fit, plain and coded;
3. switches: one at a time from the defaults, each in ROUNDS processes (best process counts), kept above the noise;
4. confirmation: defaults against the chosen settings, rounds alternated, at depth 0 and 4,096 when the context allows;
5. checks: idx8 weights on the GPU (coded files; the x3 decoder and product too), KLD against a CPU reference, generated tokens;
6. KV cache types (KV_TYPES, plain file): speed at depth, KLD against the f16 cache, cache size; suggested, never applied;
7. report.md (what was chosen and every alert), best_plain.env and best_coded.env, runs.jsonl (every run, raw samples).

Alerts flag what needs a person: a run that failed, a fall in speed when one more layer goes to the GPU (memory spilled),
wrong weights, a KLD worse than the defaults', wide spreads, or no gain at all. RESULTS.md section 62 has the first runs.

    python3 autotune.py --bin BUILD/bin --model M.gguf [--coded M-idx8.gguf] [--ref-bin REF/bin] --text C1p.txt --out DIR
"""

import argparse
import json
import os
import re
import shutil
import statistics as st
import struct
import subprocess
import sys
import time
from pathlib import Path

ROUNDS = 3  # processes per setting in tune() and confirm(), alternated
MIN_GAIN = (
    0.02  # a switch is kept when it raises the rate (tokens/s) by at least this fraction
)
SPILL = 0.6  # one more GPU layer and the rate falls under this fraction of the previous: memory spilled

# name, values tried (first: the default), what it applies to, the objective it is judged on
KNOBS = [
    ("LLAMA_IDX8_VARIANT", ["16", "3", "4", "32"], "coded_dense", "tg"),
    ("LLAMA_IDX8_T", ["256", "128", "512"], "coded", "tg"),
    ("LLAMA_IDX8_MAX_PER_SM", ["32", "4", "8"], "coded", "tg"),
    # blocks per launch: "0" one tile per block, the HIP default since RESULTS.md section 99 (1.07x on the MI300X)
    ("LLAMA_IDX8_BLOCKS", ["-", "0"], "coded", "tg"),
    ("LLAMA_IDX8_DECODE_T", ["256", "128", "512"], "coded", "pp"),
    ("LLAMA_IDX8_TILES", ["1", "2", "4"], "coded", "pp"),
    ("LLAMA_IDX8_X3", ["-", "0"], "coded", "tg"),
    ("LLAMA_IDX8_SM_IL", ["-", "0", "1"], "coded", "tg"),
    ("LLAMA_BF16_MMV", ["-", "1", "0"], "plain_16bit", "tg"),
    ("LLAMA_BF16_T", ["32", "64", "128"], "plain_16bit", "tg"),
    ("LLAMA_BF16_MMV_MOE", ["0", "1"], "plain_bf16_moe", "tg"),
    # warps x rows per block at one column for Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS (RESULTS.md sections 84, 87); plain first
    ("LLAMA_MMVQ_PLAIN", ["-", "1x4", "1x2", "2x2", "4x1"], "mmvq_types", "tg"),
    ("LLAMA_MMVQ_FUSED", ["-", "1x2", "1x1", "2x1", "4x1"], "mmvq_types", "tg"),
    ("GQZ_FA_G6", ["-", "0", "1"], "gqa6", "tg_deep"),
    ("GQZ_FA_SCAN_MIN", ["-", "256", "1024"], "all", "pp"),
    ("GQZ_FA_STRIDE", ["-", "128", "256"], "all", "pp"),
    ("GQZ_FA_PB_MAX", ["-", "-1", "2"], "all", "pp"),
    # llama.cpp's own options (2026-11-14; the reading of 8f97d82da's source, P4 and P14): a name starting with "-" is
    # a command-line option, passed as arguments (Runner.run), not an environment variable. Split runs only: threads
    # (llama.cpp's default against one fewer, "cores-1") and the thread pool's polling (default 50 against 0).
    ("-t", ["-", "cores-1"], "split", "tg"),
    ("--poll", ["-", "0"], "split", "tg"),
    ("GGML_CUDA_GRAPH_OPT", ["-", "1"], "all", "tg"),
    # our patch (2026-11-14): CUDA graphs kept on pre-Volta GPUs, which stock disables (no effect from Volta on)
    ("LLAMA_CUDA_GRAPHS_PASCAL", ["-", "1"], "all", "tg"),
]
LIVE = {"LLAMA_GQZ_LIVE": "2", "LLAMA_IDX8_FUSED": "1"}
# Switches with no effect on AMD (HIP builds, 2026-11-26): the mmvq warps x rows tables our patch reads are NVIDIA's
# (llamacpp_gqz/README.md: "still not on AMD"), and the Pascal graph switch acts below Volta only. Skipped there.
NVIDIA_ONLY = {"LLAMA_MMVQ_PLAIN", "LLAMA_MMVQ_FUSED", "LLAMA_CUDA_GRAPHS_PASCAL"}
AMD = False  # set in main from the GPU query
MMVQ_TYPES = (
    "Q8_0",
    "Q6_K",
    "Q5_K",
    "Q4_K",
    "IQ4_XS",
)  # the types LLAMA_MMVQ_PLAIN / _FUSED act on

# KV cache types (-ctk, -ctv) tried on the plain file; the first is llama.cpp's default. They change the results, so they
# are suggested in the report, never applied. q8_0-q4_0 needs the pair compiled (GGML_CUDA_FA_QUANTS, our patch's default
# list has it since 2026-11-12); without it flash attention converts K and V to f16 (RESULTS.md section 85).
KV_TYPES = [("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")]
KV_KLD_MAX = 0.01  # a KV type is suggested only below this mean KLD against the f16 cache (our threshold)
FA_FALLBACK = "converting K and V to f16"
KV_BYTES = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q4_0": 18 / 32,
}  # bytes per element (ggml block sizes)


def kv_mib(f, k, v, ctx):
    """Estimated cache size in MiB at ctx tokens: every layer, full attention (an over-estimate for sliding-window
    layers). MLA (a kv_lora_rank in the header, deepseek2): one latent of kv_lora_rank + the rope dimension per token and
    layer, in the K type, no V (llama-kv-cache.cpp, has_v = !is_mla; until 2026-11-14 heads x (key + value) were
    counted, several times the real size). The fallback when llama.cpp's own size line (kv_logged_mib, printed at
    -lv 4) is missing. None when the header lacks a dimension."""
    if f.get("kv_lora_rank"):
        if not (f.get("n_layer") and f.get("rope_dim")):
            return None
        per_tok = (f["kv_lora_rank"] + f["rope_dim"]) * KV_BYTES[k]
        return round(f["n_layer"] * per_tok * ctx / 2**20, 1)
    if not (
        f.get("n_layer")
        and f.get("kv_heads")
        and f.get("key_len")
        and f.get("value_len")
    ):
        return None
    per_tok = f["kv_heads"] * (
        f["key_len"] * KV_BYTES[k] + f["value_len"] * KV_BYTES[v]
    )
    return round(f["n_layer"] * per_tok * ctx / 2**20, 1)


KV_SIZE_LINE = re.compile(r"llama_kv_cache: size = *([0-9.]+) MiB")


def kv_logged_mib(text):
    """The cache size llama.cpp allocated, from its log at -lv 4 (llama-kv-cache.cpp: "llama_kv_cache: size = X MiB
    (N cells, ...)"); a model with sliding-window layers has two caches and two lines, summed. None without a line."""
    sizes = [float(x) for x in KV_SIZE_LINE.findall(text)]
    return round(sum(sizes), 2) if sizes else None


GGUF_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
GGML_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    20: "IQ4_NL",
    23: "IQ4_XS",
    24: "I8",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
}


def read_gguf(path: Path) -> dict:
    """The header of a GGUF file: key-values (arrays skipped) and tensors (name, shape, type, bytes)."""

    def rd(f, fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def rd_str(f):
        return f.read(rd(f, "<Q")).decode("utf-8", "replace")

    def rd_val(f, t):
        if t == 8:
            return rd_str(f)
        if t == 9:
            at, n = rd(f, "<I"), rd(f, "<Q")
            # fixed-size elements: one seek (a 151k-token vocabulary was 450k small reads)
            if at in GGUF_SCALAR:
                f.seek(n * struct.calcsize(GGUF_SCALAR[at]), 1)
            else:
                for _ in range(n):
                    rd_val(f, at)
            return None
        return rd(f, GGUF_SCALAR[t])

    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        rd(f, "<I")
        n_t, n_kv = rd(f, "<Q"), rd(f, "<Q")
        kv = {}
        for _ in range(n_kv):
            k = rd_str(f)
            kv[k] = rd_val(f, rd(f, "<I"))
        ts = []
        for _ in range(n_t):
            name = rd_str(f)
            dims = [rd(f, "<Q") for _ in range(rd(f, "<I"))]
            ts.append(
                {
                    "name": name,
                    "dims": dims,
                    "type": GGML_TYPES.get(rd(f, "<I"), "?"),
                    "off": rd(f, "<Q"),
                }
            )
        align = kv.get("general.alignment", 32) or 32
        start = (f.tell() + align - 1) // align * align
    size = path.stat().st_size
    ts.sort(key=lambda t: t["off"])
    for i, t in enumerate(ts):
        t["bytes"] = (ts[i + 1]["off"] if i + 1 < len(ts) else size - start) - t["off"]
    return {"kv": kv, "tensors": ts, "size": size}


def model_facts(g: dict) -> dict:
    kv, arch = g["kv"], g["kv"].get("general.architecture", "?")
    heads, kv_heads = (
        kv.get(f"{arch}.attention.head_count"),
        kv.get(f"{arch}.attention.head_count_kv"),
    )
    emb = kv.get(f"{arch}.embedding_length")
    types: dict = {}
    for t in g["tensors"]:
        types[t["type"]] = types.get(t["type"], 0) + t["bytes"]
    return {
        "arch": arch,
        "n_layer": kv.get(f"{arch}.block_count", 0),
        "n_expert": kv.get(f"{arch}.expert_count", 0) or 0,
        "n_ctx_train": kv.get(f"{arch}.context_length", 0),
        "gqa": heads // kv_heads
        if isinstance(heads, int) and isinstance(kv_heads, int) and kv_heads
        else 0,
        "idx8": any(
            t["name"].endswith(".idx8") or t["type"] == "I8" for t in g["tensors"]
        ),
        "types": {
            k: round(v / 2**20, 1)
            for k, v in sorted(types.items(), key=lambda kv: -kv[1])
        },
        "size": g["size"],
        "kv_heads": kv_heads if isinstance(kv_heads, int) else 0,
        "key_len": kv.get(f"{arch}.attention.key_length")
        or (
            emb // heads
            if isinstance(emb, int) and isinstance(heads, int) and heads
            else 0
        ),
        "kv_lora_rank": kv.get(f"{arch}.attention.kv_lora_rank", 0) or 0,
        "rope_dim": kv.get(f"{arch}.rope.dimension_count", 0) or 0,
        "value_len": kv.get(f"{arch}.attention.value_length")
        or (
            emb // heads
            if isinstance(emb, int) and isinstance(heads, int) and heads
            else 0
        ),
    }


def split_cli(env, cmd):
    """Keys starting with "-" are llama.cpp options chosen by tune (KNOBS): appended to the command as arguments; the
    rest stay environment variables."""
    cli = [x for k, v in sorted(env.items()) if k.startswith("-") for x in (k, v)]
    return {k: v for k, v in env.items() if not k.startswith("-")}, [*cmd, *cli]


def resolve(values):
    """KNOBS values with "cores-1" replaced by this host's CPU count minus one (at least 1)."""
    return [
        str(max(1, (os.cpu_count() or 2) - 1)) if v == "cores-1" else v for v in values
    ]


class Runner:
    def __init__(self, a):
        self.a, self.out, self.n = a, Path(a.out), 0
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / "runs.jsonl", "a")  # noqa: SIM115 - open for the whole run, closed at exit
        self.alerts: list[str] = []
        self.last_err = ""

    def run(self, tag, cmd, env=None, timeout=3600, parse=None):
        """One command; stdout and stderr kept in logs/, a line in runs.jsonl (with parse(stdout)'s fields)."""
        self.n += 1
        env, cmd = split_cli(env or {}, cmd)
        e = dict(os.environ)
        e.update(env)
        t0 = time.time()
        try:
            p = subprocess.run(
                cmd, check=False, env=e, capture_output=True, text=True, timeout=timeout
            )
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            rc, out, err = -9, "", "timeout"
        stem = self.out / "logs" / f"{self.n:03d}_{tag}"
        stem.parent.mkdir(exist_ok=True)
        stem.with_suffix(".out").write_text(out)
        stem.with_suffix(".err").write_text(err)
        rec = {
            "n": self.n,
            "tag": tag,
            "cmd": cmd,
            "env": env or {},
            "rc": rc,
            "s": round(time.time() - t0, 1),
        }
        if parse:
            rec.update(parse(out))
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if rc != 0:
            self.alerts.append(
                f"run {self.n} ({tag}) exited {rc}: logs/{stem.name}.err"
            )
        return rc, out, err

    def bench(self, tag, model, env, args, reps=3, bin_dir=None):
        """llama-bench, JSON lines: {(test, depth): [tokens/s samples]}. Flash attention on unless env carries "-fa"
        (fa_check): llama-bench runs every value of a repeated option, so the default is replaced, not followed."""
        env = dict(env or {})
        fa = env.pop("-fa", "1")
        cmd = [
            str(Path(bin_dir or self.a.bin) / "llama-bench"),
            "-m",
            str(model),
            "-r",
            str(reps),
            "-fa",
            fa,
            "-o",
            "jsonl",
            *args,
        ]
        rc, out, err = self.run(
            tag,
            cmd,
            env,
            parse=lambda o: {
                "samples": {f"{k[0]}@{k[1]}": v for k, v in bench_samples(o).items()}
            },
        )
        self.last_err = err
        return bench_samples(out) if rc == 0 else {}

    def serve(self, tag, model, env, args, ctx, prompt, timeout=900):
        """llama-server with args at context ctx (-np 1, flash attention on as run_ce.sh), one completion of prompt
        (16 tokens); True when the server came up, answered and was still running after it. Logs and a runs.jsonl line
        as run()."""
        import socket
        import urllib.request

        self.n += 1
        env, cli = split_cli(dict(env or {}), [])
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            port = so.getsockname()[1]
        cmd = [
            str(Path(self.a.bin) / "llama-server"),
            "-m",
            str(model),
            *args,
            *cli,
            "-fa",
            "on",
            "-c",
            str(ctx),
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        stem = self.out / "logs" / f"{self.n:03d}_{tag}"
        stem.parent.mkdir(exist_ok=True)
        e = dict(os.environ)
        e.update(env)
        t0, why = time.time(), ""
        with (
            open(stem.with_suffix(".out"), "w") as fo,
            open(stem.with_suffix(".err"), "w") as fe,
        ):
            p = subprocess.Popen(cmd, env=e, stdout=fo, stderr=fe)
            url = f"http://127.0.0.1:{port}"
            up = False
            while time.time() - t0 < timeout and p.poll() is None:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=5) as h:
                        up = h.status == 200
                except OSError:
                    up = False
                if up:
                    break
                time.sleep(1)
            ok = False
            if not up:
                why = (
                    "did not come up" if p.poll() is None else f"exited {p.returncode}"
                )
            else:
                req = urllib.request.Request(
                    url + "/completion",
                    data=json.dumps({"prompt": prompt, "n_predict": 16}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        ok = resp.status == 200 and "content" in json.loads(resp.read())
                    why = "" if ok else "no completion"
                except (OSError, ValueError) as x:
                    why = f"request failed: {x}"
                time.sleep(1)
                if p.poll() is not None:
                    ok, why = False, f"exited {p.returncode} after the request"
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        rec = {
            "n": self.n,
            "tag": tag,
            "cmd": cmd,
            "env": env,
            "rc": 0 if ok else 1,
            "s": round(time.time() - t0, 1),
            "served": ok,
            "why": why,
        }
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        return ok, why


def bench_samples(out):
    res = {}
    for line in out.splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        res[("pp" if j["n_gen"] == 0 else "tg", j.get("n_depth", 0))] = j["samples_ts"]
    return res


def med(v):
    return st.median(v) if v else 0.0


def spread(v):
    return (max(v) - min(v)) / med(v) if v and med(v) else 0.0


def applies(scope, f, coded, split=False):
    return {
        "split": split,
        "coded": coded,
        "coded_dense": coded and not f["n_expert"],
        "plain_16bit": not coded and any(t in f["types"] for t in ("BF16", "F16")),
        "plain_bf16_moe": not coded and f["n_expert"] > 0 and "BF16" in f["types"],
        "gqa6": f["gqa"] == 6,
        "mmvq_types": any(t in f["types"] for t in MMVQ_TYPES),
        "all": True,
    }[scope]


def placement(r, model, f, coded, vram_mib, depth=0):
    """Layers on the GPU (and pinned host memory or not). Returns (args, env, notes). depth > 0 (--place-depth): the
    layer count is chosen by the generation rate at that depth, not at 0 (the KV cache then takes its room on the GPU;
    P1 of the 2026-11-13 reading, a hypothesis: the depth-4096 collapse of section 90)."""
    base_env = dict(LIVE) if coded else {}
    if f["size"] < 0.80 * vram_mib * 2**20:
        return ["-ngl", "99"], base_env, ["fits: every layer on the GPU"]
    per_layer = f["size"] / max(1, f["n_layer"])
    guess = max(0, int((0.80 * vram_mib * 2**20) / per_layer))
    tried, notes = {}, []
    for pinned in ("1", "0"):
        env = dict(base_env)
        if pinned == "0":
            env["GGML_CUDA_NO_PINNED"] = "1"
        prev = None
        for ngl in range(max(0, guess - 2), min(f["n_layer"], guess + 3) + 1):
            res = r.bench(
                f"place_ngl{ngl}_pin{pinned}",
                model,
                env,
                [
                    "-ngl",
                    str(ngl),
                    "-p",
                    "0",
                    "-n",
                    "32",
                    *(["-d", str(depth)] if depth else []),
                ],
                reps=2,
            )
            rate = med(res.get(("tg", depth), []))
            tried[(ngl, pinned)] = rate
            if prev and rate < SPILL * prev:
                why = "the run failed" if not rate else "memory spilled"
                r.alerts.append(
                    f"speed falls at {ngl} GPU layers (pinned {pinned}): {rate:.2f} after {prev:.2f} tokens/s, {why}"
                )
                break
            prev = rate
    (ngl, pinned), rate = max(tried.items(), key=lambda kv: kv[1])
    notes.append(
        "placement tried (layers, pinned): "
        + ", ".join(f"{k[0]}/{k[1]}: {v:.2f}" for k, v in sorted(tried.items()))
    )
    env = dict(base_env)
    if pinned == "0":
        env["GGML_CUDA_NO_PINNED"] = "1"
    return ["-ngl", str(ngl)], env, notes


def choose(per, values):
    """The value to keep from per-process rates ({value: [rate per process]}, values[0] the default): (value, noise,
    gain needed). A value's rate is its best process's median (some processes run every setting slower, sections 84,
    87); noise is the gap between the default's two best processes; a value must beat the default by
    max(MIN_GAIN, 2 x noise). Values within that margin of the best qualifying one tie, and the first in KNOBS' order
    among them is taken, so near-equal values do not flip between runs (section 88)."""
    rates = {v: max(x) for v, x in per.items()}
    top = sorted(per[values[0]], reverse=True)
    noise = (top[0] - top[1]) / top[0] if len(top) > 1 and top[0] else 1.0
    need = max(MIN_GAIN, 2 * noise)
    base = rates[values[0]]
    ok = [v for v in values[1:] if rates[v] > base * (1 + need)]
    if not ok:
        return values[0], noise, need
    best = max(rates[v] for v in ok)
    return next(v for v in ok if rates[v] >= best / (1 + need)), noise, need


def tune(r, model, f, coded, args, env, rounds=None):
    """One switch at a time from the defaults. Each value is measured in `rounds` processes, the values alternated, and
    choose() picks one; a value other than the default is measured again against the default in new processes and kept
    only if choose() keeps it again."""
    rounds = rounds or ROUNDS
    deep = f["n_ctx_train"] >= 4608
    obj_args = {
        "tg": ["-p", "0", "-n", "64"],
        "pp": ["-p", "512", "-n", "0"],
        "tg_deep": ["-p", "0", "-n", "64", "-d", "4096" if deep else "0"],
    }
    chosen, notes = dict(env), []
    split = "-ngl" in args and args[args.index("-ngl") + 1] != "99"
    for name, values, scope, obj in KNOBS:
        if not applies(scope, f, coded, split) or (AMD and name in NVIDIA_ONLY):
            continue
        values = resolve(values)
        key = ("pp" if obj == "pp" else "tg", 4096 if obj == "tg_deep" and deep else 0)

        def measure(v, tag, name=name, obj=obj, key=key):
            e = dict(chosen)
            if v == "-":
                e.pop(name, None)
            else:
                e[name] = v
            res = r.bench(f"knob_{name}_{v}{tag}", model, e, [*args, *obj_args[obj]])
            return med(res.get(key, []))

        per = {v: [] for v in values}
        for i in range(rounds):
            for v in values:
                per[v].append(measure(v, f"_r{i + 1}"))
        best_val, noise, need = choose(per, values)
        note = (
            f"{name} ({obj}): "
            + ", ".join(f"{v}: {'/'.join(f'{x:.2f}' for x in per[v])}" for v in values)
            + f" (per process; noise {100 * noise:.1f}%, gain needed {100 * need:.1f}%) -> {best_val}"
        )
        if best_val != values[0]:
            # the choice measured again in new processes, an independent second look (section 88: a gain moved by about
            # 2 % between two runs, more than the gap between processes within one)
            again = {values[0]: [], best_val: []}
            for i in range(rounds):
                for v in (values[0], best_val):
                    again[v].append(measure(v, f"_check{i + 1}"))
            kept, _n2, need2 = choose(again, [values[0], best_val])
            note += (
                f"; again {values[0]}: {'/'.join(f'{x:.2f}' for x in again[values[0]])}, "
                f"{best_val}: {'/'.join(f'{x:.2f}' for x in again[best_val])} (gain needed {100 * need2:.1f}%) -> {kept}"
            )
            best_val = kept
        if best_val != values[0]:
            if best_val == "-":
                chosen.pop(name, None)
            else:
                chosen[name] = best_val
        notes.append(note)
    return chosen, notes


def confirm(r, model, f, args, default_env, tuned_env, rounds=None):
    """Defaults against the chosen settings, processes alternated; returns each test's per-process medians."""
    rounds = rounds or ROUNDS
    depths = "0,4096" if f["n_ctx_train"] >= 4608 else "0"
    acc = {"default": {}, "tuned": {}}
    per = {"default": {}, "tuned": {}}
    for i in range(rounds):
        for kind, e in (("default", default_env), ("tuned", tuned_env)):
            res = r.bench(
                f"confirm_{kind}_r{i + 1}",
                model,
                e,
                [*args, "-p", "512", "-n", "128", "-d", depths],
            )
            for k, v in res.items():
                acc[kind].setdefault(k, []).extend(v)
                per[kind].setdefault(k, []).append(med(v))
    for kind, tests in acc.items():
        for k, v in tests.items():
            if spread(v) > 0.10:
                r.alerts.append(
                    f"{kind} {k[0]} at depth {k[1]}: samples spread {100 * spread(v):.0f}% ({min(v):.2f}-{max(v):.2f} tokens/s)"
                )
    return per


def kld(r, a, model, env, base, ngl, tag):
    pp = Path(a.bin) / "llama-perplexity"
    common = [
        "-f",
        a.text,
        "-c",
        str(a.kld_ctx),
        "--chunks",
        "1",
        "-b",
        "1",
        "-ub",
        "1",
    ]
    if base:
        cmd = [
            str(pp),
            "-m",
            str(model),
            *common,
            "-ngl",
            "0",
            "--kl-divergence-base",
            str(r.out / "base.kld"),
        ]
        r.run(
            tag,
            cmd,
            {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""},
            timeout=6 * 3600,
        )
        return None
    cmd = [
        str(pp),
        "-m",
        str(model),
        *common,
        *ngl,
        "--kl-divergence-base",
        str(r.out / "base.kld"),
        "--kl-divergence",
    ]
    _rc, out, err = r.run(tag, cmd, env, timeout=6 * 3600)
    for line in (out + err).splitlines():
        if line.strip().startswith("Mean    KLD:"):
            return float(line.split()[2])
    return None


# the patch's check lines (gqz_stream.patch: fused_check, x3_cols_check, the OpenCL check), each "...: N weights, K wrong"
CHECK_LINE = re.compile(r"(?<![A-Za-z0-9_])(IDX8|X3_DECODE|X3_COLS)_CHECK ")


def check_counts(err):
    """(checks run, wrong weights, checks that could not run) from the stderr of a LLAMA_IDX8_CHECK run. The x3
    decoder's (X3_DECODE_CHECK) and the x3 product's (X3_COLS_CHECK) lines count too; until 2026-11-13 only IDX8_CHECK
    lines did, so wrong weights from those two were not seen."""
    lines = [x for x in err.splitlines() if CHECK_LINE.search(x)]
    nomem = sum("no device memory" in x for x in lines)
    wrong = sum(int(x.split(" wrong")[0].split()[-1]) for x in lines if " wrong" in x)
    return len(lines) - nomem, wrong, nomem


def gpu_check(r, a, coded, env, ngl):
    cmd = [
        str(Path(a.bin) / "llama-gqz-prof"),
        "-m",
        str(coded),
        "-f",
        a.text,
        "-np",
        "8",
        "-n",
        "1",
        *ngl,
    ]
    _rc, _out, err = r.run(
        "check_idx8", cmd, {**env, "LLAMA_IDX8_CHECK": "1"}, timeout=6 * 3600
    )
    return check_counts(err)


def tokens(r, a, model, env, ngl, tag):
    cmd = [
        str(Path(a.bin) / "llama-gqz-prof"),
        "-m",
        str(model),
        "-f",
        a.text,
        "-np",
        "32",
        "-n",
        "64",
        "-c",
        "512",
        "-r",
        "1",
        *ngl,
    ]
    _rc, out, _err = r.run(tag, cmd, env)
    return next((x for x in out.splitlines() if x.startswith("tokens")), "")


def kv_choose(rows, tol=MIN_GAIN, kld_max=KV_KLD_MAX):
    """From the KV rows ({(k, v): {mib, kld, deep, compiled}}, deep = generation rate at depth / f16's), the suggestions:
    (smallest cache among the types at least as fast as f16 within tol, smallest cache at any speed). Only compiled types
    under kld_max that are smaller than f16 count; None where none qualifies."""
    f16 = rows.get(("f16", "f16"), {}).get("mib")
    ok = [
        (x["mib"], -x["deep"], kv)
        for kv, x in rows.items()
        if kv != ("f16", "f16")
        and x.get("compiled")
        and x.get("kld") is not None
        and x["kld"] < kld_max
        and x.get("mib") is not None
        and (f16 is None or x["mib"] < f16)
        and x.get("deep") is not None
    ]
    fast = [o for o in ok if -o[1] >= 1 - tol]
    return (min(fast)[2] if fast else None, min(ok)[2] if ok else None)


def kv_cache(r, a, model, f, args, env):
    """KV cache types on the plain file: generation at depth 0 and kv_depth, KLD against the f16 cache on the GPU, the
    cache's size estimated from the header (kv_mib). Returns the report lines; suggestions only, nothing applied."""
    depth = min(a.kv_depth, max(0, (f["n_ctx_train"] or a.kv_depth) - 128))
    pp = Path(a.bin) / "llama-perplexity"
    common = [
        "-f",
        a.text,
        "-c",
        str(a.kv_ctx),
        "--chunks",
        str(a.kv_chunks),
        "-fa",
        "on",
        *args,
    ]
    base = r.out / "kv_base.kld"
    # -lv 4: llama.cpp then logs the cache size it allocated (kv_logged_mib); KLD lines stay on stdout, unprefixed
    _rc, _out, base_err = r.run(
        "kv_kld_base",
        [
            str(pp),
            "-m",
            str(model),
            *common,
            "-lv",
            "4",
            "--kl-divergence-base",
            str(base),
        ],
        env,
    )
    rows = {}
    if kv_mib(f, "f16", "f16", 1) is None:
        r.alerts.append(
            "KV: the header lacks a dimension for the cache size; no KV type suggested"
        )
    for k, v in KV_TYPES:
        res = r.bench(
            f"kv_bench_{k}_{v}",
            model,
            env,
            [*args, "-ctk", k, "-ctv", v, "-p", "0", "-n", "64", "-d", f"0,{depth}"],
        )
        row = {
            "compiled": FA_FALLBACK not in r.last_err,
            "tg0": med(res.get(("tg", 0), [])),
            "tgd": med(res.get(("tg", depth), [])),
            "kld": 0.0 if (k, v) == ("f16", "f16") else None,
            "top": None,
            "mib": None,
        }
        err = ""
        # f16 is the base (kv_kld_base); until 2026-11-13 it ran a second time here, without --kl-divergence, which
        # only wrote the base file again
        if (k, v) != ("f16", "f16"):
            cmd = [
                str(pp),
                "-m",
                str(model),
                *common,
                "-ctk",
                k,
                "-ctv",
                v,
                "-lv",
                "4",
                "--kl-divergence-base",
                str(base),
                "--kl-divergence",
            ]
            _rc, out, err = r.run(f"kv_kld_{k}_{v}", cmd, env)
            for line in (out + err).splitlines():
                s = line.strip()
                if s.startswith("Mean    KLD:"):
                    row["kld"] = float(s.split()[2])
                elif s.startswith("Same top p:"):
                    row["top"] = float(s.split()[3])
        logged = kv_logged_mib(base_err if (k, v) == ("f16", "f16") else err)
        row["mib"] = logged if logged is not None else kv_mib(f, k, v, a.kv_ctx)
        row["mib_src"] = "logged" if logged is not None else "estimated"
        if not row["compiled"] or FA_FALLBACK in err:
            row["compiled"] = False
            r.alerts.append(
                f"KV {k}-{v}: flash attention has no kernel for this pair in this build and converts K and V to f16 (slow); "
                f'rebuild with -DGGML_CUDA_FA_QUANTS="...;{k}-{v}" to use it'
            )
        rows[(k, v)] = row
    f16 = rows[("f16", "f16")]
    for row in rows.values():
        row["deep"] = row["tgd"] / f16["tgd"] if f16["tgd"] and row["tgd"] else None
    fast, small = kv_choose(rows)
    rep = [
        "## KV cache types (suggestions, not applied)",
        "",
        (
            f"KLD against the f16 cache on the GPU, {a.kv_chunks} chunks of {a.kv_ctx} tokens; generation of 64 tokens "
            f"at depth 0 and {depth}; cache size at context {a.kv_ctx} as llama.cpp logs it, else estimated from the header. Suggested only under KLD "
            f"{KV_KLD_MAX}."
        ),
        "",
        f"| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at {depth} | rate at {depth} / f16 | kernel |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (k, v), x in rows.items():
        deep = "" if x["deep"] is None else f"{x['deep']:.3f}"
        kernel = "compiled" if x["compiled"] else "converted to f16"
        rep.append(
            f"| {k} {v} | {x['mib']} ({x.get('mib_src', 'estimated')}) | {x['kld']} | {x['top']} | {x['tg0']:.2f} | {x['tgd']:.2f} | {deep} | {kernel} |"
        )
    rep.append("")
    if fast:
        rep.append(
            f"Suggested: `-ctk {fast[0]} -ctv {fast[1]}`: cache {rows[fast]['mib']} MiB against {f16['mib']}, "
            f"KLD {rows[fast]['kld']}, rate at depth {depth} {rows[fast]['deep']:.3f} of f16's."
        )
    if small and small != fast:
        rep.append(
            f"{'Smaller still' if fast else 'Smallest'}, slower at depth: `-ctk {small[0]} -ctv {small[1]}`: cache "
            f"{rows[small]['mib']} MiB, KLD {rows[small]['kld']}, rate at depth {depth} {rows[small]['deep']:.3f} of f16's."
        )
    if not fast and not small:
        rep.append(f"No KV type under KLD {KV_KLD_MAX}: keep f16.")
    rep.append("")
    # the base stays for fa_check (main deletes it after)
    return rep, fast, small


def server_check(r, a, model, args, env):
    """The placement through llama-server at context a.server_ctx with one prompt of a third of it (from a.text): GPU
    layers taken off one at a time until the server answers and stays up. llama-bench, which chooses the placement,
    does not hold the server's buffers: on 2026-11-14 a placement it chose aborted llama-server with CUDA out of memory
    at the first long request (RESULTS.md section 93). Returns (args, notes)."""
    ngl = int(args[args.index("-ngl") + 1])
    text = Path(a.text).read_text(errors="replace")
    prompt = text[
        : a.server_ctx
    ]  # about 3 characters per token in code: a third of the context
    tried = []
    while ngl >= 0:
        ok, why = r.serve(
            f"server_ngl{ngl}", model, env, ["-ngl", str(ngl)], a.server_ctx, prompt
        )
        tried.append(f"{ngl}: {'ok' if ok else why}")
        if ok:
            break
        r.alerts.append(
            f"llama-server at -ngl {ngl}, context {a.server_ctx}: {why}; one GPU layer fewer"
        )
        ngl -= 1
    notes = [f"server check (context {a.server_ctx}): " + ", ".join(tried)]
    if ngl < 0:
        r.alerts.append("llama-server failed at every GPU layer count; placement kept")
        return list(args), notes
    out = list(args)
    out[out.index("-ngl") + 1] = str(ngl)
    return out, notes


FA_KLD_MAX = (
    KV_KLD_MAX  # flash attention off is suggested only below this mean KLD against on
)


def fa_check(r, a, model, f, args, env, base):
    """Flash attention off (-fa 0) against on (-fa 1, autotune's and run_ce.sh's setting): prompt (512) and generation
    (64) at depth 0 and the KV depth, ROUNDS processes each, alternated; KLD of off against on (base: the f16 cache with
    flash attention on, kv_cache's, written here if missing). A suggestion like the KV types (the rounding changes), not
    applied: suggested when choose() keeps off on generation at depth and its KLD is under FA_KLD_MAX. RESULTS.md
    section 94: off generated 2.41x as fast at depth 4096 on DeepSeek-Coder-V2-Lite (MLA, heads 576/512) split on a
    GTX 1050 Ti. A quantized V cache needs flash attention on (llama.cpp's llama-context.cpp). Returns (lines, suggest)."""
    depth = min(a.kv_depth, max(0, (f["n_ctx_train"] or a.kv_depth) - 128))
    per = {"1": {}, "0": {}}
    for i in range(ROUNDS):
        for v in ("1", "0"):
            res = r.bench(
                f"fa{v}_r{i + 1}",
                model,
                {**env, "-fa": v},
                [*args, "-p", "512", "-n", "64", "-d", f"0,{depth}"],
                reps=2,
            )
            for k, x in res.items():
                per[v].setdefault(k, []).append(med(x))
    pp = Path(a.bin) / "llama-perplexity"
    common = ["-f", a.text, "-c", str(a.kv_ctx), "--chunks", str(a.kv_chunks), *args]
    if not Path(base).exists():
        r.run(
            "fa_kld_base",
            [
                str(pp),
                "-m",
                str(model),
                *common,
                "-fa",
                "on",
                "--kl-divergence-base",
                str(base),
            ],
            env,
        )
    _rc, out, err = r.run(
        "fa_kld_off",
        [
            str(pp),
            "-m",
            str(model),
            *common,
            "-fa",
            "off",
            "--kl-divergence-base",
            str(base),
            "--kl-divergence",
        ],
        env,
    )
    kl = top = None
    for line in (out + err).splitlines():
        x = line.strip()
        if x.startswith("Mean    KLD:"):
            kl = float(x.split()[2])
        elif x.startswith("Same top p:"):
            top = float(x.split()[3])
    key = ("tg", depth)
    on, off = per["1"].get(key) or [0.0], per["0"].get(key) or [0.0]
    choice, noise, need = choose({"1": on, "0": off}, ["1", "0"])
    suggest = choice == "0" and kl is not None and kl < FA_KLD_MAX
    rep = [
        "## Flash attention (suggestion, not applied)",
        "",
        (
            f"`-fa 0` against `-fa 1`, {ROUNDS} processes each, alternated; tokens/s, best process's median. KLD of off "
            f"against on: {a.kv_chunks} chunks of {a.kv_ctx} tokens, f16 cache."
        ),
        "",
        "| test | -fa 1 | -fa 0 | off / on |",
        "|---|---|---|---|",
    ]
    for k in sorted(set(per["1"]) | set(per["0"])):
        x1, x0 = max(per["1"].get(k) or [0.0]), max(per["0"].get(k) or [0.0])
        rep.append(
            f"| {k[0]} at depth {k[1]} | {x1:.2f} | {x0:.2f} | {x0 / x1 if x1 else 0:.3f} |"
        )
    rep += [
        "",
        (
            f"Generation at depth {depth}: noise {100 * noise:.1f}%, gain needed {100 * need:.1f}% -> -fa {choice}; "
            f"KLD {kl}, same top {top} %."
        ),
    ]
    if suggest:
        rep.append(
            "Suggested: `-fa 0` (check the prompt rows above; a quantized V cache needs flash attention on)."
        )
    else:
        rep.append("Flash attention on kept.")
    if kl is None:
        r.alerts.append("flash attention off: KLD not measured")
    rep.append("")
    return rep, suggest


def gpu_vram_mib(smi_out, alerts, default=4096):
    """Memory of the first GPU from nvidia-smi's csv (name, driver, memory.total, compute_cap). "[N/A]" (some vGPU and
    MIG setups), no GPU, or several GPUs: the default or the first, with an alert (until 2026-11-14 [N/A] raised)."""
    lines = [x for x in smi_out.splitlines() if x.strip()]
    if len(lines) > 1:
        alerts.append(f"{len(lines)} GPUs: placement uses the first one's memory")
    try:
        return int(lines[0].split(",")[2])
    except (IndexError, ValueError):
        alerts.append(
            f"GPU memory not read from nvidia-smi ({smi_out.strip()!r}); placement assumes {default} MiB"
        )
        return default


def amd_gpu_csv(alerts):
    """'name, driver, memory MiB, gfx' of GPU 0 from amd-smi static (the fields gpu_vram_mib reads), or '?'."""

    def run(*a):
        return subprocess.run(
            ["amd-smi", "static", "-g", "0", *a],
            check=False,
            capture_output=True,
            text=True,
        ).stdout

    try:
        vram = run("--vram")
        mb = int(re.search(r"SIZE:\s*(\d+)\s*MB", vram).group(1))
        asic = run("--asic")
        name = re.search(r"MARKET_NAME:\s*(.+)", asic).group(1).strip()
        gfx = re.search(r"TARGET_GRAPHICS_VERSION:\s*(\S+)", asic)
        drv = re.search(r"VERSION:\s*(\S+)", run("--driver"))
        return f"{name}, {drv.group(1) if drv else '?'}, {mb}, {gfx.group(1) if gfx else '?'}"
    except (AttributeError, ValueError, OSError) as e:
        alerts.append(f"amd-smi not read ({e!r})")
        return "?"


def build_id(bin_dir):
    """sha256 prefixes of the build's libraries (norm 1.4: which llama.cpp produced the report)."""
    import hashlib

    out = {}
    for name in ("libggml-cuda.so", "libggml-hip.so", "libggml-base.so", "libllama.so"):
        p = bin_dir / name
        if p.exists():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def env_file(name, args, tuned, kv, fa_off=False):
    """best_<kind>.env: a header with llama.cpp's arguments (placement and the chosen command-line options, which
    run_ce.sh reads from it), the KV and flash attention suggestions as comments, then the environment switches one per
    line."""
    _env, cli_args = split_cli(tuned, list(args))
    lines = [f"# {name}: llama.cpp arguments {' '.join(cli_args)}"]
    lines += [
        f"# KV cache suggested (not applied, see report.md): -ctk {x[0]} -ctv {x[1]}"
        for x in kv
    ]
    if fa_off:
        lines.append(
            "# flash attention off suggested (not applied, see report.md): -fa 0 (not with a quantized V cache)"
        )
    lines += [f"{k}={v}" for k, v in sorted(tuned.items()) if not k.startswith("-")]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--bin",
        required=True,
        help="our build's bin directory (llama-bench, llama-perplexity, llama-gqz-prof)",
    )
    ap.add_argument("--model", required=True, help="the plain GGUF")
    ap.add_argument(
        "--coded", help="its idx8 GGUF (BF16/F16 tensors coded); tuned and checked too"
    )
    ap.add_argument(
        "--ref-bin", help="llama.cpp without the patch, for a comparison in the report"
    )
    ap.add_argument("--text", required=True, help="text for prompts and KLD")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kld-ctx", type=int, default=256)
    ap.add_argument(
        "--no-kld",
        action="store_true",
        help="skip the CPU reference (slow for large models on a slow CPU)",
    )
    ap.add_argument(
        "--no-kv", action="store_true", help="skip the KV cache types (-ctk, -ctv)"
    )
    ap.add_argument(
        "--kv-only",
        action="store_true",
        help="placement and KV cache types of the plain file only",
    )
    ap.add_argument(
        "--kv-depth",
        type=int,
        default=8192,
        help="depth of the KV speed test (capped by the model's context)",
    )
    ap.add_argument("--kv-ctx", type=int, default=2048, help="context of the KV KLD")
    ap.add_argument(
        "--place-depth",
        type=int,
        default=0,
        help="choose the GPU layer count by the generation rate at this depth (0: at depth 0, as before 2026-11-14)",
    )
    ap.add_argument("--kv-chunks", type=int, default=2, help="chunks of the KV KLD")
    ap.add_argument(
        "--no-fa", action="store_true", help="skip flash attention off against on"
    )
    ap.add_argument(
        "--server-ctx",
        type=int,
        default=4096,
        help="context of the llama-server check of a split placement (0: no check)",
    )
    a = ap.parse_args()
    r = Runner(a)
    kv_fast = kv_small = None
    fa_off = False
    global AMD
    smi = shutil.which("nvidia-smi")
    if not smi and shutil.which(
        "amd-smi"
    ):  # AMD (2026-11-26): name and VRAM from amd-smi, in nvidia-smi's csv layout
        AMD = True
        gpu = amd_gpu_csv(r.alerts)
    gpu = (
        gpu
        if AMD
        else (
            subprocess.run(
                [
                    smi,
                    "--query-gpu=name,driver_version,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if smi
            else "?"
        )
    )
    vram = gpu_vram_mib(gpu, r.alerts)
    cond = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu,
        "host": os.uname().machine,
        "env_commit": os.environ.get("COMMIT", "?"),
        "argv": sys.argv,
        "build": build_id(Path(a.bin)),
    }
    files = {"plain": Path(a.model)}
    if a.coded:
        files["coded"] = Path(a.coded)
    report = [
        f"# autotune: {files['plain'].name}",
        "",
        f"Conditions: {json.dumps(cond)}",
        "",
    ]
    best = {}
    for kind, path in files.items():
        coded = kind == "coded"
        f = model_facts(read_gguf(path))
        report += [f"## {kind}: {path.name}", "", f"Header: {json.dumps(f)}", ""]
        args, env, notes = placement(r, path, f, coded, vram, a.place_depth)
        if a.server_ctx and args[args.index("-ngl") + 1] != "99":
            args, snotes = server_check(r, a, path, args, env)
            notes += snotes
        report += [f"- {n}" for n in notes] + [
            f"- placement: {' '.join(args)} {env}",
            "",
        ]
        if a.kv_only:
            lines, kv_fast, kv_small = kv_cache(r, a, path, f, args, env)
            report += lines
            if not a.no_fa:
                lines, fa_off = fa_check(
                    r, a, path, f, args, env, r.out / "kv_base.kld"
                )
                report += lines
            (r.out / "kv_base.kld").unlink(missing_ok=True)
            best[kind] = (args, env, env)
            break
        tuned, notes = tune(r, path, f, coded, args, env)
        report += [f"- {n}" for n in notes] + [""]
        acc = confirm(r, path, f, args, env, tuned)
        report.append(
            "| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |"
        )
        report.append("|---|---|---|---|")
        gain, loss = False, False
        for k in sorted(acc["default"]):
            d, t = max(acc["default"][k]), max(acc["tuned"].get(k, []) or [0.0])
            ratio = d / t if t else 9.0
            gain |= ratio < 1 - MIN_GAIN
            loss |= ratio > 1 + MIN_GAIN
            report.append(
                f"| {k[0]} at depth {k[1]} | {d:.2f} | {t:.2f} | {ratio:.3f} |"
            )
        if tuned == env:
            report.append("\nThe defaults were kept: no switch gained enough.")
        elif loss:
            r.alerts.append(
                f"{kind}: the chosen switches lose over {100 * MIN_GAIN:.0f}% on some test when confirmed; keep the defaults"
            )
            tuned = env
        elif not gain:
            r.alerts.append(
                f"{kind}: the chosen switches gained under {100 * MIN_GAIN:.0f}% when confirmed; keep the defaults"
            )
            tuned = env
        if a.ref_bin and not coded:
            ref = r.bench(
                f"reference_{kind}",
                path,
                {},
                [*args, "-p", "512", "-n", "128"],
                bin_dir=a.ref_bin,
            )
            report.append(
                f"\nReference llama.cpp: pp512 {med(ref.get(('pp', 0), [])):.2f}, tg128 {med(ref.get(('tg', 0), [])):.2f} tokens/s"
                if ref
                else "\nReference llama.cpp: failed"
            )
        if coded:
            n_t, wrong, nomem = gpu_check(r, a, path, tuned, args)
            report.append(
                f"\nGPU check (LLAMA_IDX8_CHECK, tuned settings): {n_t} checks (IDX8, X3_DECODE, X3_COLS lines), "
                f"{wrong} wrong, {nomem} not run (no device memory)"
            )
            if wrong or not n_t or nomem:
                r.alerts.append(
                    f"coded: {wrong} wrong weights in {n_t} checks, {nomem} checks not run"
                )
        report.append("")
        if not coded and not a.no_kv:
            lines, kv_fast, kv_small = kv_cache(r, a, path, f, args, tuned)
            report += lines
        if not coded and not a.no_fa:
            lines, fa_off = fa_check(r, a, path, f, args, tuned, r.out / "kv_base.kld")
            report += lines
        (r.out / "kv_base.kld").unlink(missing_ok=True)
        best[kind] = (args, env, tuned)
    if not a.no_kld and not a.kv_only:
        kld(r, a, files["plain"], {}, True, None, "kld_cpu_base")
        rows = []
        for kind, (args, default_env, tuned) in best.items():
            d = kld(r, a, files[kind], default_env, False, args, f"kld_{kind}_defaults")
            t = kld(r, a, files[kind], tuned, False, args, f"kld_{kind}_tuned")
            rows.append(f"| {kind} | {d} | {t} |")
            if d is not None and t is not None and t > 1.5 * d + 0.0005:
                r.alerts.append(
                    f"{kind}: KLD against the CPU {t} tuned, {d} with defaults"
                )
            if d is None or t is None:
                r.alerts.append(f"{kind}: KLD not measured")
        report += [
            "## KLD against a CPU reference of the plain file",
            "",
            "| file | defaults | tuned |",
            "|---|---|---|",
            *rows,
            "",
        ]
    if "coded" in best and "plain" in best:
        tp = tokens(
            r, a, files["plain"], best["plain"][2], best["plain"][0], "tokens_plain"
        )
        tc = tokens(
            r, a, files["coded"], best["coded"][2], best["coded"][0], "tokens_coded"
        )
        same = tp == tc and tp != ""
        report.append(
            f"Generated tokens, plain and coded with their tuned settings: {'equal' if same else 'different'}"
        )
        if not same:
            r.alerts.append(
                "plain and coded generate different tokens (expected for quantized files, section 36; not for BF16)"
            )
    report += ["", "## Alerts", ""] + ([f"- {x}" for x in r.alerts] or ["- none"])
    (r.out / "report.md").write_text("\n".join(report) + "\n")
    for kind, (args, _default_env, tuned) in best.items():
        kv = (
            [x for x in dict.fromkeys((kv_fast, kv_small)) if x]
            if kind == "plain"
            else []
        )
        (r.out / f"best_{kind}.env").write_text(
            env_file(files[kind].name, args, tuned, kv, fa_off and kind == "plain")
        )
    print((r.out / "report.md").read_text())


if __name__ == "__main__":
    main()
