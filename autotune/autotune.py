"""Pick the fastest settings of our llama.cpp patch for one model on one GPU, check them, and write a report.

Every setting tried is an environment switch the patch already reads (see KNOBS); nothing is compiled. Steps:

1. conditions: GPU, driver, host memory, the model's GGUF header (read here, the model is not loaded);
2. placement: layers on the GPU (and pinned host memory or not) when the model does not fit, plain and coded;
3. switches: one at a time from the defaults, kept only when the median time improves by at least MIN_GAIN;
4. confirmation: defaults against the chosen settings, rounds alternated, at depth 0 and 4,096 when the context allows;
5. checks: idx8 weights on the GPU (coded files), KLD against a CPU reference, generated tokens;
6. report.md (what was chosen and every alert), best_plain.env and best_coded.env, runs.jsonl (every run, raw samples).

Alerts flag what needs a person: a run that failed, a fall in speed when one more layer goes to the GPU (memory spilled),
wrong weights, a KLD worse than the defaults', wide spreads, or no gain at all. RESULTS.md section 62 has the first runs.

    python3 autotune.py --bin BUILD/bin --model M.gguf [--coded M-idx8.gguf] [--ref-bin REF/bin] --text C1p.txt --out DIR
"""

import argparse
import json
import os
import shutil
import statistics as st
import struct
import subprocess
import time
from pathlib import Path

MIN_GAIN = (
    0.02  # a switch is kept when it lowers the median time by at least this fraction
)
SPILL = 0.6  # one more GPU layer and the rate falls under this fraction of the previous: memory spilled

# name, values tried (first: the default), what it applies to, the objective it is judged on
KNOBS = [
    ("LLAMA_IDX8_VARIANT", ["16", "3", "4", "32"], "coded_dense", "tg"),
    ("LLAMA_IDX8_T", ["256", "128", "512"], "coded", "tg"),
    ("LLAMA_IDX8_MAX_PER_SM", ["32", "4", "8"], "coded", "tg"),
    ("LLAMA_IDX8_DECODE_T", ["256", "128", "512"], "coded", "pp"),
    ("LLAMA_IDX8_TILES", ["1", "2", "4"], "coded", "pp"),
    ("LLAMA_IDX8_X3", ["-", "0"], "coded", "tg"),
    ("LLAMA_IDX8_X3_COLS", ["-", "0"], "coded", "tg"),
    ("LLAMA_IDX8_SM_IL", ["-", "0", "1"], "coded", "tg"),
    ("LLAMA_BF16_MMV", ["-", "1", "0"], "plain_16bit", "tg"),
    ("LLAMA_BF16_T", ["32", "64", "128"], "plain_16bit", "tg"),
    ("LLAMA_BF16_MMV_MOE", ["0", "1"], "plain_bf16_moe", "tg"),
    ("GQZ_FA_G6", ["-", "0", "1"], "gqa6", "tg_deep"),
    ("GQZ_FA_SCAN_MIN", ["-", "256", "1024"], "all", "pp"),
    ("GQZ_FA_STRIDE", ["-", "128", "256"], "all", "pp"),
    ("GQZ_FA_PB_MAX", ["-", "-1", "2"], "all", "pp"),
]
LIVE = {"LLAMA_GQZ_LIVE": "2", "LLAMA_IDX8_FUSED": "1"}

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
    }


class Runner:
    def __init__(self, a):
        self.a, self.out, self.n = a, Path(a.out), 0
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / "runs.jsonl", "a")  # noqa: SIM115 - open for the whole run, closed at exit
        self.alerts: list[str] = []

    def run(self, tag, cmd, env=None, timeout=3600, parse=None):
        """One command; stdout and stderr kept in logs/, a line in runs.jsonl (with parse(stdout)'s fields)."""
        self.n += 1
        e = dict(os.environ)
        e.update(env or {})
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
        """llama-bench, JSON lines: {(test, depth): [tokens/s samples]}."""
        cmd = [
            str(Path(bin_dir or self.a.bin) / "llama-bench"),
            "-m",
            str(model),
            "-r",
            str(reps),
            "-fa",
            "1",
            "-o",
            "jsonl",
            *args,
        ]
        rc, out, _err = self.run(
            tag,
            cmd,
            env,
            parse=lambda o: {
                "samples": {f"{k[0]}@{k[1]}": v for k, v in bench_samples(o).items()}
            },
        )
        return bench_samples(out) if rc == 0 else {}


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


def applies(scope, f, coded):
    return {
        "coded": coded,
        "coded_dense": coded and not f["n_expert"],
        "plain_16bit": not coded and any(t in f["types"] for t in ("BF16", "F16")),
        "plain_bf16_moe": not coded and f["n_expert"] > 0 and "BF16" in f["types"],
        "gqa6": f["gqa"] == 6,
        "all": True,
    }[scope]


def placement(r, model, f, coded, vram_mib):
    """Layers on the GPU (and pinned host memory or not). Returns (args, env, notes)."""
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
                ["-ngl", str(ngl), "-p", "0", "-n", "32"],
                reps=2,
            )
            rate = med(res.get(("tg", 0), []))
            tried[(ngl, pinned)] = rate
            if prev and rate < SPILL * prev:
                r.alerts.append(
                    f"speed falls at {ngl} GPU layers (pinned {pinned}): {rate:.2f} after {prev:.2f} tokens/s, memory spilled"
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


def tune(r, model, f, coded, args, env):
    """One switch at a time from the defaults; each kept only with a gain of at least MIN_GAIN in median time."""
    deep = f["n_ctx_train"] >= 4608
    obj_args = {
        "tg": ["-p", "0", "-n", "64"],
        "pp": ["-p", "512", "-n", "0"],
        "tg_deep": ["-p", "0", "-n", "64", "-d", "4096" if deep else "0"],
    }
    chosen, notes = dict(env), []
    for name, values, scope, obj in KNOBS:
        if not applies(scope, f, coded):
            continue
        key = ("pp" if obj == "pp" else "tg", 4096 if obj == "tg_deep" and deep else 0)
        rates = {}

        def measure(v, tag, name=name, obj=obj, key=key):
            e = dict(chosen)
            if v == "-":
                e.pop(name, None)
            else:
                e[name] = v
            res = r.bench(f"knob_{name}_{v}{tag}", model, e, [*args, *obj_args[obj]])
            return med(res.get(key, []))

        for v in values:
            rates[v] = measure(v, "")
        # the default measured again: the noise of this measure, here, now (section 64: 5% between two runs of one setting)
        again = measure(values[0], "_again")
        noise = (
            abs(again - rates[values[0]]) / rates[values[0]]
            if rates[values[0]]
            else 1.0
        )
        need = max(MIN_GAIN, 2 * noise)
        base = max(rates[values[0]], again)
        best_val, best_rate = values[0], base
        for v in values[1:]:
            if rates[v] > base * (1 + need) and rates[v] > best_rate:
                best_val, best_rate = v, rates[v]
        if best_val != values[0]:
            if best_val == "-":
                chosen.pop(name, None)
            else:
                chosen[name] = best_val
        notes.append(
            f"{name} ({obj}): "
            + ", ".join(f"{v}: {x:.2f}" for v, x in rates.items())
            + f", default again {again:.2f} (noise {100 * noise:.1f}%, gain needed {100 * need:.1f}%) -> {best_val}"
        )
    return chosen, notes


def confirm(r, model, f, args, default_env, tuned_env, rounds=2):
    depths = "0,4096" if f["n_ctx_train"] >= 4608 else "0"
    acc = {"default": {}, "tuned": {}}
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
    for kind, tests in acc.items():
        for k, v in tests.items():
            if spread(v) > 0.10:
                r.alerts.append(
                    f"{kind} {k[0]} at depth {k[1]}: samples spread {100 * spread(v):.0f}% ({min(v):.2f}-{max(v):.2f} tokens/s)"
                )
    return acc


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
        r.run(tag, cmd, {"CUDA_VISIBLE_DEVICES": ""}, timeout=6 * 3600)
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
    lines = [x for x in err.splitlines() if "IDX8_CHECK" in x]
    wrong = sum(int(x.split(" wrong")[0].split()[-1]) for x in lines if " wrong" in x)
    return len(lines), wrong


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
    a = ap.parse_args()
    r = Runner(a)
    smi = shutil.which("nvidia-smi")
    gpu = (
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
    vram = int(gpu.split(",")[2]) if gpu.count(",") >= 3 else 4096
    cond = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu,
        "host": os.uname().machine,
        "env_commit": os.environ.get("COMMIT", "?"),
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
        args, env, notes = placement(r, path, f, coded, vram)
        report += [f"- {n}" for n in notes] + [
            f"- placement: {' '.join(args)} {env}",
            "",
        ]
        tuned, notes = tune(r, path, f, coded, args, env)
        report += [f"- {n}" for n in notes] + [""]
        acc = confirm(r, path, f, args, env, tuned)
        report.append(
            "| test | defaults (tokens/s, median) | tuned | time tuned / defaults |"
        )
        report.append("|---|---|---|---|")
        gain, loss = False, False
        for k in sorted(acc["default"]):
            d, t = med(acc["default"][k]), med(acc["tuned"].get(k, []))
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
            ref = (
                r.bench(
                    f"reference_{kind}",
                    path,
                    {},
                    [*args, "-p", "512", "-n", "128"],
                    bin_dir=a.ref_bin,
                )
                if not coded
                else {}
            )
            report.append(
                f"\nReference llama.cpp: pp512 {med(ref.get(('pp', 0), [])):.2f}, tg128 {med(ref.get(('tg', 0), [])):.2f} tokens/s"
                if ref
                else "\nReference llama.cpp: failed"
            )
        if coded:
            n_t, wrong = gpu_check(r, a, path, tuned, args)
            report.append(
                f"\nGPU check (LLAMA_IDX8_CHECK, tuned settings): {n_t} tensors, {wrong} wrong"
            )
            if wrong or not n_t:
                r.alerts.append(
                    f"coded: {wrong} wrong weights in {n_t} checked tensors"
                )
        best[kind] = (args, env, tuned)
        report.append("")
    if not a.no_kld:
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
        lines = [f"# {files[kind].name}: llama.cpp arguments {' '.join(args)}"] + [
            f"{k}={v}" for k, v in sorted(tuned.items())
        ]
        (r.out / f"best_{kind}.env").write_text("\n".join(lines) + "\n")
    print((r.out / "report.md").read_text())


if __name__ == "__main__":
    main()
