"""Tests of results/code_eval/code_eval.py on a HumanEval-shaped problem (no model, no server).

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- run_program returning True whatever the exit status: test_check_wrong fails.
- extract_code never putting the prompt before code without the entry point: test_extract_signature_missing fails.
- extract_code without dropping a lone language line: test_extract_language_on_its_own_line fails.
- run_program without its wall limit (timeout=None): test_check_timeout fails (the program sleeps 60 s).
- run_program without stdin=DEVNULL (2026-11-13): test_check_stdin_empty fails (input() waits for the open pipe).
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
