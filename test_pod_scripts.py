"""Run scripts with fake tools on PATH (no pod, GPU or network): results/pods/watch_pod.sh (fake ssh, runpodctl,
sleep) and results/code_eval/run_ce.sh (fake llama.cpp binaries, curl, nvidia-smi, sleep and code_eval.py)."""

import hashlib
import os
import subprocess
import time
from pathlib import Path

import pytest

WATCH = Path(__file__).parent / "results" / "pods" / "watch_pod.sh"


def fake_bin(d: Path, ssh: str) -> Path:
    b = d / "bin"
    b.mkdir()
    (b / "ssh").write_text(f"#!/bin/bash\n{ssh}\n")
    (b / "runpodctl").write_text(
        '#!/bin/bash\n[ "$1" = user ] && echo \'{"clientBalance": 50}\'\necho "$@" >> "$(dirname "$0")/calls"\n'
    )
    (b / "sleep").write_text("#!/bin/bash\nexit 0\n")
    for f in b.iterdir():
        f.chmod(0o755)
    return b


def watch(tmp_path, ssh, stall=4):
    b = fake_bin(tmp_path, ssh)
    out = tmp_path / "out"
    env = {
        **os.environ,
        "PATH": f"{b}:{os.environ['PATH']}",
        "STALL_MIN": str(stall),
        "FETCH_TIMEOUT": "5",
    }
    cmd = [
        "bash",
        str(WATCH),
        "podid",
        "1.2.3.4",
        "22",
        str(out),
        str(int(time.time())),
        "1",
    ]
    try:
        subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=30, check=False
        )
    except subprocess.TimeoutExpired:
        pytest.fail("watch_pod.sh did not end (loop with sleep made a no-op)")
    return (out / "session.log").read_text(), (b / "calls").read_text()


def test_unreachable_pod_ends_as_stalled(tmp_path):
    """ssh never answers: the watcher ends by the stall rule and deletes the pod. Mutant (2026-11-13): the old rule,
    which reset the count when there was no answer: the watcher never ends (the test fails at the timeout)."""
    log, calls = watch(tmp_path, "exit 255")
    assert "end: log still or pod unreachable for 4 min" in log
    assert "pod delete podid" in calls


def test_growing_log_does_not_stall(tmp_path):
    """The pod answers with a size that grows each time and ALL_DONE on the third check: the watcher ends as done."""
    ssh = (
        'n=$(cat "$(dirname "$0")/n" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$(dirname "$0")/n"\n'
        'case "$*" in *tar*) exit 1;; esac\n'
        'echo "$((n * 100)) $([ $n -ge 3 ] && echo 1 || echo 0) up"'
    )
    log, calls = watch(tmp_path, ssh, stall=4)
    assert "end: done" in log
    assert "pod delete podid" in calls


RUN_CE = Path(__file__).parent / "results" / "code_eval" / "run_ce.sh"


def run_ce(
    tmp_path,
    server_up,
    ce_rc=0,
    ppl="echo 'Final estimate: PPL = 1.0 +/- 0.1'",
    pin=True,
):
    b = tmp_path / "bin"
    b.mkdir()
    tools = {
        "curl": 'echo \'{"status":"ok"}\'; exit 0' if server_up else "exit 7",
        "sleep": "exit 0",
        "nvidia-smi": "echo GPU, 1.0",
        "llama-perplexity": ppl,
        "llama-server": "exec /bin/sleep 60",
    }
    for name, body in tools.items():
        (b / name).write_text(f"#!/bin/bash\n{body}\n")
        (b / name).chmod(0o755)
    (b / "libggml-cuda.so").write_bytes(b"x")
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    at = tmp_path / "at"
    at.mkdir()
    (at / "best_plain.env").write_text("# m.gguf: llama.cpp arguments -ngl 99\n")
    w = tmp_path / "w"
    w.mkdir()
    (w / "code_flask.txt").write_text("x\n")
    (w / "HumanEval.jsonl.gz").write_bytes(b"x")
    ce = tmp_path / "ce.py"
    ce.write_text(
        f"import sys\nopen({str(tmp_path / 'ce_calls')!r}, 'a').write(sys.argv[1] + '\\n')\nsys.exit({ce_rc})\n"
    )
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{b}:{os.environ['PATH']}",
        "B": str(tmp_path),
        "M": str(tmp_path / "m.gguf"),
        "AT_DIR": str(at),
        "CE": str(ce),
        "W": str(w),
        "O": str(tmp_path / "o"),
        "TAG": "t",
        "COMMIT": "c",
    }
    if pin:  # the fakes' own sha256 prefixes; without them the script's pinned values (section 91's inputs) apply
        for k, f in (
            ("FLASK_SHA", w / "code_flask.txt"),
            ("HEVAL_SHA", w / "HumanEval.jsonl.gz"),
        ):
            env[k] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    r = subprocess.run(
        ["bash", str(RUN_CE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    calls = tmp_path / "ce_calls"
    return r.returncode, r.stdout, calls.read_text().split() if calls.exists() else []


def test_run_ce_server_down(tmp_path):
    """The server never answers: no test runs, exit 1. Mutant (2026-11-13): the old script, which ran the prompts and
    HumanEval against no server and exited 0: fails."""
    rc, out, calls = run_ce(tmp_path, server_up=False)
    assert rc == 1 and calls == [] and "not up" in out


def test_run_ce_exit_status(tmp_path):
    """The server answers: both tests run; exit 0, and 1 when code_eval.py fails."""
    rc, _out, calls = run_ce(tmp_path, server_up=True)
    assert rc == 0 and calls == ["prompts", "humaneval"]
    (tmp_path / "x").mkdir()
    rc, _out, _calls = run_ce(tmp_path / "x", server_up=True, ce_rc=1)
    assert rc == 1


def test_run_ce_inputs_pinned(tmp_path):
    """Inputs whose sha256 differs from the pinned prefixes: the run stops before any step, exit 1. Mutant: the check
    removed (the script as of 2026-11-13): fails."""
    rc, out, calls = run_ce(tmp_path, server_up=True, pin=False)
    assert rc == 1 and calls == [] and "FATAL" in out


def test_run_ce_ppl_line_in_kld_mode(tmp_path):
    """With --kl-divergence llama-perplexity prints "Mean PPL(Q)", not "Final estimate": the log line keeps it.
    Mutant: the old pattern (Final estimate only): fails."""
    ppl = "echo 'Mean PPL(Q)                   :   2.005166 ±   0.023792'; echo 'Mean    KLD:   0.010958 ±   0.000284'"
    rc, out, _calls = run_ce(tmp_path, server_up=True, ppl=ppl)
    assert rc == 0 and "2.005166" in out and "0.010958" in out
