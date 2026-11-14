"""Tests of results/code_eval/code_eval.py on a HumanEval-shaped problem (no model, no server).

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- run_program returning True whatever the exit status: test_check_wrong fails.
- extract_code never putting the prompt before code without the entry point: test_extract_signature_missing fails.
- extract_code without dropping a lone language line: test_extract_language_on_its_own_line fails.
- run_program without its wall limit (timeout=None): test_check_timeout fails (the program sleeps 60 s).
- run_program without stdin=DEVNULL (2026-11-13): test_check_stdin_empty fails (input() waits for the open pipe).
- extract_code without OPEN_BLOCK (2026-11-14): test_extract_unclosed_block fails (the fence line is in the program).
- humaneval resume with json.loads on every line: test_humaneval_resume_drops_torn_last_line fails (JSONDecodeError).
- prompts without the try around chat: test_prompts_failed_request_does_not_stop fails (OSError).
- rescore writing summary_rescored.json whatever the tag: test_rescore_tag_keeps_earlier_files fails.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "results" / "code_eval"))
import code_eval as ce

PROBLEM = {
    "task_id": "T/0",
    "prompt": 'def add(a, b):\n    """Return a + b."""\n',
    "entry_point": "add",
    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
}


def test_extract_python_block():
    ans = "Here:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert (
        ce.extract_code(ans, PROBLEM["prompt"], "add")
        == "def add(a, b):\n    return a + b\n"
    )


def test_extract_signature_missing():
    ans = "```\n    return a + b\n```"
    code = ce.extract_code(ans, PROBLEM["prompt"], "add")
    assert code.startswith(PROBLEM["prompt"]) and code.endswith("return a + b\n")


def test_extract_language_on_its_own_line():
    # Qwen2.5-Coder-14B opens blocks as ``` then "python" on the next line (section 91)
    ans = "```\npython\ndef add(a, b):\n    return a + b\n```"
    code = ce.extract_code(ans, PROBLEM["prompt"], "add")
    assert code == "def add(a, b):\n    return a + b\n"
    assert ce.check(PROBLEM, code)[0]


def test_check_right():
    ok, err = ce.check(PROBLEM, "def add(a, b):\n    return a + b\n")
    assert ok, err


def test_check_wrong():
    ok, err = ce.check(PROBLEM, "def add(a, b):\n    return a - b\n")
    assert not ok and "AssertionError" in err


def test_check_timeout():
    # sleeps without using CPU, so only the wall limit (15 s) stops it
    t0 = time.time()
    ok, _err = ce.check(
        PROBLEM, "import time\ndef add(a, b):\n    time.sleep(60)\n    return a + b\n"
    )
    assert not ok and time.time() - t0 < 30


def test_check_stdin_empty():
    """A program that reads stdin gets EOF at once, even when the caller's stdin is a pipe that stays open."""
    import os

    r, w = os.pipe()
    saved = os.dup(0)
    os.dup2(r, 0)
    try:
        t0 = time.time()
        ok, err = ce.run_program("input()\n", wall=5)
    finally:
        os.dup2(saved, 0)
        for fd in (saved, r, w):
            os.close(fd)
    assert not ok and "EOFError" in err and time.time() - t0 < 4


def test_extract_unclosed_block():
    # an answer cut by max_tokens inside its block (no closing fence): the block's code, not the fence line
    ans = "Sure:\n```python\ndef add(a, b):\n    return a + b\n"
    code = ce.extract_code(ans, PROBLEM["prompt"], "add")
    assert code == "def add(a, b):\n    return a + b\n"
    assert ce.check(PROBLEM, code)[0]


def _data(tmp_path, n=2):
    import gzip
    import json

    p = tmp_path / "he.jsonl.gz"
    with gzip.open(p, "wt") as g:
        for i in range(n):
            g.write(json.dumps(PROBLEM | {"task_id": f"T/{i}"}) + "\n")
    return p


def test_humaneval_resume_drops_torn_last_line(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    out = tmp_path / "out"
    out.mkdir()
    good = {
        "task_id": "T/0",
        "answer": "",
        "code": "",
        "passed": True,
        "error": "",
        "usage": {},
        "s": 1.0,
    }
    (out / "samples.jsonl").write_text(
        json.dumps(good) + "\n" + '{"task_id": "T/1", "answ'
    )
    calls = []

    def fake_chat(server, content, max_tokens, timeout=1800):
        calls.append(content)
        return (
            "```python\ndef add(a, b):\n    return a + b\n```",
            {"completion_tokens": 5},
            1.0,
        )

    monkeypatch.setattr(ce, "chat", fake_chat)
    ce.humaneval(
        SimpleNamespace(out=str(out), data=str(_data(tmp_path)), limit=0, server="x")
    )
    rows = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
    assert [r["task_id"] for r in rows] == ["T/0", "T/1"] and len(calls) == 1
    assert json.loads((out / "summary.json").read_text())["passed"] == 2


def test_prompts_failed_request_does_not_stop(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    def fake_chat(server, content, max_tokens, timeout=1800):
        if "LRUCache" in content:
            raise OSError("connection refused")
        return "ok", {"completion_tokens": 1}, 0.5

    monkeypatch.setattr(ce, "chat", fake_chat)
    ce.prompts(SimpleNamespace(out=str(tmp_path), server="x"))
    rows = [
        json.loads(x) for x in (tmp_path / "prompts.jsonl").read_text().splitlines()
    ]
    assert (
        len(rows) == len(ce.PROMPTS)
        and "error" in rows[0]["usage"]
        and rows[1]["answer"] == "ok"
    )


def test_rescore_tag_keeps_earlier_files(tmp_path):
    import json
    from types import SimpleNamespace

    row = {
        "task_id": "T/0",
        "answer": "```python\ndef add(a, b):\n    return a + b\n",
        "passed": False,
    }
    (tmp_path / "samples.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "summary_rescored.json").write_text("earlier\n")
    ce.rescore(
        SimpleNamespace(out=str(tmp_path), data=str(_data(tmp_path, 1)), tag="r2")
    )
    assert (tmp_path / "summary_rescored.json").read_text() == "earlier\n"
    assert json.loads((tmp_path / "summary_r2.json").read_text())["passed"] == 1
