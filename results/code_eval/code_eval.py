"""Code tests of a model served by llama-server (section 90 onward): HumanEval pass@1 and a fixed set of coding prompts.

    python3 code_eval.py humaneval --server http://127.0.0.1:8090 --data HumanEval.jsonl.gz --out DIR [--limit N]
    python3 code_eval.py prompts   --server http://127.0.0.1:8090 --out DIR

Generation: the server's OpenAI chat endpoint, temperature 0, seed 1, max_tokens (768 HumanEval, 1024 prompts), so a
run is repeatable on one build and machine. HumanEval (openai/human-eval, MIT): the prompt asks for a self-contained
script in a markdown block (EvalPlus's wording for instruction models); the first ```python block (else the first
``` block, else an unclosed block to the end of a truncated answer, else the whole answer) is the code; if it does not define the entry point, the problem's prompt is put
before it. Each program (code + the problem's test + `check(entry_point)`) runs in its own `python3 -I` process in a
temporary directory, stdin empty, with a 15 s wall limit, 10 s CPU and 2 GiB of address space; passed = exit 0. The code is the
model's: it runs with the user's rights, limited only as above.

Output: `samples.jsonl` (one line per problem: answer, code, passed, error tail, tokens, seconds) and `summary.json`;
for prompts, `prompts.jsonl` and one `<id>.md` per prompt.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

INSTRUCTION = (
    "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
    "```\n{prompt}\n```"
)
PY_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL)
ANY_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
# an answer cut by max_tokens inside a block has no closing fence: the block to the end of the answer (as EvalPlus's
# sanitizer does; until 2026-11-14 the whole answer, fence line included, was taken as the program)
OPEN_BLOCK = re.compile(r"```[^\n]*\n(.*)\Z", re.DOTALL)
LANG_LINE = re.compile(r"\A[ \t]*(?:python3?|py)[ \t]*\n")

PROMPTS = [
    (
        "lru",
        (
            "Write a Python class LRUCache with get(key) and put(key, value) in O(1), capacity given at construction. "
            "Include a short docstring and three asserts that test it."
        ),
    ),
    (
        "bug",
        (
            "This function should return the median of a list but is wrong. Find the bug, explain it in one sentence, "
            "and give the corrected function.\n```python\ndef median(xs):\n    xs.sort()\n    n = len(xs)\n"
            "    return xs[n // 2] if n % 2 else (xs[n // 2] + xs[n // 2 + 1]) / 2\n```"
        ),
    ),
    (
        "refactor",
        (
            "Refactor this to be readable and idiomatic without changing behaviour:\n```python\ndef f(d):\n    r = []\n"
            "    for k in d.keys():\n        if d[k] != None:\n            if type(d[k]) == int:\n"
            "                if d[k] > 0:\n                    r.append((k, d[k] * 2))\n    r.sort()\n    return r\n```"
        ),
    ),
    (
        "bash",
        (
            "Write a bash script that finds the 10 largest files under a directory given as the first argument, "
            "prints size in MiB and path, and exits with an error message if the argument is missing."
        ),
    ),
    (
        "c",
        (
            "Write a C function `size_t count_words(const char *s)` that counts words separated by any whitespace, "
            "handling leading, trailing and repeated spaces, with a small main() that tests three cases."
        ),
    ),
    (
        "sql",
        (
            "Tables: orders(id, customer_id, total, created_at) and customers(id, name). Write one SQL query that "
            "returns each customer's name and the total of their orders in 2024, highest first, including customers "
            "with no orders (total 0)."
        ),
    ),
]


def chat(
    server: str, content: str, max_tokens: int, timeout: int = 1800
) -> tuple[str, dict, float]:
    body = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": 1,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return (
        d["choices"][0]["message"]["content"] or "",
        d.get("usage", {}),
        time.time() - t0,
    )


def extract_code(answer: str, prompt: str, entry_point: str) -> str:
    m = PY_BLOCK.search(answer) or ANY_BLOCK.search(answer) or OPEN_BLOCK.search(answer)
    code = m.group(1) if m else answer
    # a block opened as "```" with the language on the next line (Qwen2.5-Coder-14B, section 91): drop that line
    code = LANG_LINE.sub("", code, count=1)
    if not re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
        code = prompt + code
    return code


def _limits():
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))


def run_program(program: str, wall: int = 15) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "prog.py"
        p.write_text(program)
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(p)],
                check=False,
                cwd=d,
                capture_output=True,
                stdin=subprocess.DEVNULL,  # input() gets EOF, not the caller's terminal or pipe (until 2026-11-13)
                text=True,
                timeout=wall,
                preexec_fn=_limits,
                env={"PATH": os.environ.get("PATH", "")},
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return r.returncode == 0, (r.stderr or "")[-400:]


def check(problem: dict, code: str) -> tuple[bool, str]:
    program = code + "\n\n" + problem["test"] + f"\n\ncheck({problem['entry_point']})\n"
    return run_program(program)


def humaneval(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.data, "rt") as g:
        probs = [json.loads(x) for x in g if x.strip()]
    if a.limit:
        probs = probs[: a.limit]
    done = {}
    sp = out / "samples.jsonl"
    if sp.exists():
        lines = sp.read_text().splitlines()
        for i, x in enumerate(lines):
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                # a process killed while writing leaves a partial last line (desktop power loss, 2026-11-13): drop it
                # and redo that problem; a bad line elsewhere is not a torn write, so it stays an error
                if i != len(lines) - 1:
                    raise
                print(f"dropped a partial last line of {sp}", flush=True)
                sp.write_text("".join(y + "\n" for y in lines[:-1]))
                break
            done[r["task_id"]] = r
    with open(sp, "a") as f:
        for pr in probs:
            if pr["task_id"] in done:
                continue
            try:
                ans, usage, s = chat(
                    a.server, INSTRUCTION.format(prompt=pr["prompt"].strip()), 768
                )
            except Exception as e:  # noqa: BLE001 - a failed request is recorded, not fatal
                ans, usage, s = "", {"error": str(e)}, 0.0
            code = extract_code(ans, pr["prompt"], pr["entry_point"])
            ok, err = check(pr, code)
            r = {
                "task_id": pr["task_id"],
                "answer": ans,
                "code": code,
                "passed": ok,
                "error": err,
                "usage": usage,
                "s": round(s, 2),
            }
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[pr["task_id"]] = r
            print(
                f"{pr['task_id']}: {'pass' if ok else 'fail'} ({s:.0f} s)", flush=True
            )
    rs = [done[p["task_id"]] for p in probs if p["task_id"] in done]
    toks = sum(r["usage"].get("completion_tokens", 0) for r in rs)
    secs = sum(r["s"] for r in rs)
    summ = {
        "problems": len(rs),
        "passed": sum(r["passed"] for r in rs),
        "pass_at_1": sum(r["passed"] for r in rs) / max(1, len(rs)),
        "completion_tokens": toks,
        "seconds": round(secs, 1),
        "tokens_per_s": round(toks / secs, 3) if secs else None,
        "failed_requests": sum("error" in r["usage"] for r in rs),
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))


def rescore(a):
    """samples.jsonl's answers extracted and run again; writes samples_<tag>.jsonl and summary_<tag>.json (tag
    "rescored" by default; a new tag keeps an earlier rescore's committed files)."""
    out = Path(a.out)
    with gzip.open(a.data, "rt") as g:
        probs = {p["task_id"]: p for p in (json.loads(x) for x in g if x.strip())}
    rs = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
    with open(out / f"samples_{a.tag}.jsonl", "w") as f:
        for r in rs:
            pr = probs[r["task_id"]]
            r["code"] = extract_code(r["answer"], pr["prompt"], pr["entry_point"])
            r["passed"], r["error"] = check(pr, r["code"])
            f.write(json.dumps(r) + "\n")
    summ = {
        "problems": len(rs),
        "passed": sum(r["passed"] for r in rs),
        "pass_at_1": sum(r["passed"] for r in rs) / max(1, len(rs)),
    }
    (out / f"summary_{a.tag}.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))


def prompts(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w") as f:
        for pid, text in PROMPTS:
            try:
                ans, usage, s = chat(a.server, text, 1024)
            except Exception as e:  # noqa: BLE001 - a failed request is recorded, as in humaneval
                ans, usage, s = "", {"error": str(e)}, 0.0
            f.write(
                json.dumps(
                    {
                        "id": pid,
                        "prompt": text,
                        "answer": ans,
                        "usage": usage,
                        "s": round(s, 2),
                    }
                )
                + "\n"
            )
            (out / f"{pid}.md").write_text(
                f"# {pid}\n\n**Prompt**\n\n{text}\n\n**Answer** ({s:.0f} s)\n\n{ans}\n"
            )
            print(
                f"{pid}: {usage.get('completion_tokens')} tokens, {s:.0f} s", flush=True
            )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("humaneval")
    h.add_argument("--server", required=True)
    h.add_argument("--data", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--limit", type=int, default=0)
    s = sub.add_parser(
        "rescore",
        help="score stored answers again (samples.jsonl) with the current extraction",
    )
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True, help="the humaneval output dir")
    s.add_argument(
        "--tag",
        default="rescored",
        help="output names samples_<tag>.jsonl, summary_<tag>.json",
    )
    p = sub.add_parser("prompts")
    p.add_argument("--server", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"humaneval": humaneval, "prompts": prompts, "rescore": rescore}[a.cmd](a)


if __name__ == "__main__":
    main()
