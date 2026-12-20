"""The Bash exit trap uploads a complete log that is no longer being written."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from batch_runtime import bootstrap


@pytest.mark.parametrize("main_code,upload_fails,expected_code,attempts", [
    (0, False, 0, 1),
    (17, False, 17, 1),
    (0, True, 1, 4),
    (17, True, 17, 4),
])
def test_final_log_is_stable_and_exit_status_is_preserved(
        tmp_path, main_code, upload_fails, expected_code, attempts):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    cloud = binaries / "gcloud"
    cloud.write_text(f"#!{sys.executable}\n" + '''
import json
import os
from pathlib import Path
import shutil
import sys
import time

log, exit_record = map(Path, sys.argv[3:5])
before = log.read_bytes()
print("upload progress on stdout", flush=True)
print("upload progress on stderr", file=sys.stderr, flush=True)
time.sleep(.05)
stable = log.read_bytes() == before
with Path(os.environ["UPLOAD_ATTEMPTS"]).open("a") as handle:
    handle.write(json.dumps({"stable": stable, "complete": before.endswith(
        b"complete final experiment message\\n")}) + "\\n")
if not stable:
    print("ERROR: Source file size changed post-initiation.", file=sys.stderr)
    raise SystemExit(1)
if os.environ["UPLOAD_FAILS"] == "1":
    raise SystemExit(1)
destination = Path(os.environ["UPLOADED"])
shutil.copyfile(log, destination / log.name)
shutil.copyfile(exit_record, destination / exit_record.name)
''')
    cloud.chmod(0o755)

    # Use the real generated logging/EXIT-trap setup, without installing the
    # production runtime. The retry sleep is irrelevant to this regression.
    preamble = bootstrap(["unused"], "gs://example/run", "0" * 64).split(
        "apt-get -o APT::Update::Error-Mode=any", 1)[0]
    workspace = tmp_path / "workspace"
    preamble = preamble.replace("/workspace", shlex.quote(str(workspace)))
    script = preamble + "\nsleep() { :; }\n" + "\n".join([
        "printf 'experiment output on stdout\\n'",
        "printf 'experiment output on stderr\\n' >&2",
        "printf 'complete final experiment message\\n' >&2",
        f"exit {main_code}",
    ])
    env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
        UPLOAD_ATTEMPTS=str(tmp_path / "attempts.jsonl"),
        UPLOAD_FAILS=str(int(upload_fails)), UPLOADED=str(uploaded))
    result = subprocess.run(["bash", "-c", script], env=env,
                            capture_output=True, text=True, timeout=10)

    assert result.returncode == expected_code, result.stderr
    records = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert len(records) == attempts
    assert all(row == {"stable": True, "complete": True} for row in records)
    assert "experiment output on stdout" in result.stdout
    assert "experiment output on stderr" in result.stdout
    assert result.stdout.count("upload progress on stdout") == attempts
    assert result.stderr.count("upload progress on stderr") == attempts
    log = (workspace / "batch-run.log").read_text()
    assert log.endswith("complete final experiment message\n")
    assert "upload progress" not in log
    assert json.loads((workspace / "batch-exit.json").read_text()) == {"exit_code": main_code}
    if not upload_fails:
        assert (uploaded / "batch-run.log").read_text() == log
        assert json.loads((uploaded / "batch-exit.json").read_text()) == {"exit_code": main_code}
