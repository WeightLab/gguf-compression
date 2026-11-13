"""results/pods/watch_pod.sh with fake ssh, runpodctl and sleep on PATH (no pod, no network)."""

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
