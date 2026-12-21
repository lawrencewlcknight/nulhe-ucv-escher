"""Offline, immutable round-robin preparation and create-only submission."""
import importlib.util
import json
import re
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("checkpoint_round_robin_launcher", root / "tools/launch_checkpoint_round_robin.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_bundle_resource_design_sources_and_bounds(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Offline preparation must not access cloud"))
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    assert launcher.validate_prepared(root) == plan
    assert re.fullmatch(r"hulhe-p200-p320-round-robin-\d{8}-\d{6}", plan["job_name"])
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["runtime_revision"] == 2
    assert plan["bucket_location"] == "EUROPE-WEST1" and plan["bucket_location_type"] == "region"
    assert plan["labels"] == ["P200", "P212", "P224", "P248", "P272", "P296", "P308", "P320"]
    assert len(plan["matchups"]) == 28
    assert plan["target_pairs_per_matchup"] == plan["target_groups"] == 1_000_000
    assert plan["total_hands"] == 56_000_000
    assert plan["workers"] == 16 and plan["torch_threads_per_worker"] == 1
    assert not plan["pilot_groups"] and not plan["search"] and not plan["fo2"]
    assert plan["common_deals_across_matchups"] and plan["seat_swapped_duplicate_pairs"]
    assert not plan["score_dependent_stopping"] and not plan["adaptive_matchup_selection"]
    assert plan["setup_max_seconds"] == 3600 and plan["evaluation_max_seconds"] == 50400
    assert plan["finalization_reserve_seconds"] == 3600 and plan["task_max_seconds"] == 61200
    assert plan["setup_includes_worker_initialization"] and plan["play_clock_starts_after_all_workers_ready"]
    assert len(plan["source_objects"]) == 24
    assert all(row["generation"].isdigit() and len(row["sha256"]) == 64 for row in plan["source_objects"].values())
    assert "paired_scores.jsonl" not in plan["download_files"] and "completion.json" in plan["download_files"]
    job = json.loads((root / "job.json").read_text())
    task_group, = job["taskGroups"]
    assert task_group["taskCount"] == task_group["parallelism"] == task_group["taskCountPerNode"] == 1
    task = task_group["taskSpec"]
    assert task["maxRetryCount"] == 0 and task["maxRunDuration"] == "61200s"
    assert task["computeResource"] == {"cpuMilli": 16000, "memoryMib": 54000}
    allocation = job["allocationPolicy"]
    policy = allocation["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-16" and policy["bootDisk"]["sizeGb"] == 100
    assert policy["provisioningModel"] == "STANDARD"
    assert allocation["location"] == {"allowedLocations": ["regions/us-central1"]}
    script = (root / "run.sh").read_text()
    assert script.index("CHECKPOINT_ROUND_ROBIN_TASK_STARTED_UNIX") < script.index("apt-get")
    assert "timeout --signal=TERM --kill-after=15s 61185s" in script
    assert '"${ROUND_ROBIN_BOOTSTRAP_REMAINING}s"' in script
    assert "3600 - $(date +%s)" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "--task-max-seconds 61200" in script and "--smoke" not in script
    assert "hulhe_escher.checkpoint_round_robin_cloud" in script
    assert "default-jdk" not in script and "build-essential" not in script and ".[parallel]" not in script
    assert "for attempt in 1 2 3 4;" in script
    public_permissions = "chmod 0644 /usr/share/keyrings/cloud.google.gpg /etc/apt/sources.list.d/google-cloud-sdk.list"
    assert "umask 077" in script
    assert script.index("gpg --dearmor") < script.index(public_permissions)
    updates = [match.start() for match in re.finditer(r"apt-get[^\n]*update -qq", script)]
    assert len(updates) == 2 and updates[0] < script.index(public_permissions) < updates[1]
    assert "signed-by=/usr/share/keyrings/cloud.google.gpg" in script
    assert "--allow-unauthenticated" not in script and "trusted=yes" not in script
    assert script.index('exec 1>&3 2>&4 3>&- 4>&-') < script.index('wait "$log_tee_pid"') < script.index('gcloud storage cp /workspace/batch-run.log')
    with tarfile.open(root / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hulhe_escher/data/checkpoint_round_robin_sources.json" in names
    assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".log", ".so", ".env")) for name in names)


def test_stdlib_only_cli_preparation_and_shell_syntax(tmp_path, launcher):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "stdlib"
    result = subprocess.run([sys.executable, "-S", "tools/launch_checkpoint_round_robin.py", "--output", str(output)],
                            cwd=root, check=True, capture_output=True, text=True)
    assert re.fullmatch(r"hulhe-p200-p320-round-robin-\d{8}-\d{6}", json.loads(result.stdout)["job_name"])
    subprocess.run(["bash", "-n", str(output / "run.sh")], check=True)


@pytest.mark.parametrize("field,value", [("workers", 8), ("target_groups", 100),
    ("seed", 1), ("machine", "c4-standard-48"), ("evaluation_max_seconds", 60000),
    ("project", "clever-overview-399515"), ("pilot_groups", 10)])
def test_scientific_or_budget_plan_tampering_rejected(tmp_path, launcher, field, value):
    plan = launcher.build_bundle(tmp_path / "bundle")
    plan[field] = value
    with pytest.raises(ValueError):
        launcher.validate_plan(plan)


def test_source_pin_mutation_rejected_even_with_recomputed_plan_hash(tmp_path, launcher):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    plan["source_objects"]["P200/policy.pkl"]["generation"] = "1"
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (root / "launch.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="fixed"):
        launcher.validate_prepared(root)


def test_old_bootstrap_bundle_is_rejected_before_cloud_access(tmp_path, monkeypatch, launcher):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    plan["runtime_revision"] = 1
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (root / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Old bootstrap must stop before cloud access"))
    with pytest.raises(ValueError, match="fresh timestamped bundle"):
        launcher.submit_prepared(root)


def test_script_mutation_rejected(tmp_path, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    with (root / "run.sh").open("a") as handle:
        handle.write("echo changed\n")
    with pytest.raises(ValueError, match="configuration"):
        launcher.validate_prepared(root)


def test_all_writes_create_only_with_generation_pinned_sources(tmp_path, launcher):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    commands = plan["commands"]
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    assert len(commands) == 28
    for command in commands[:-1]:
        assert command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"]
        assert command[-1].startswith(plan["uri"] + "/")
    staged = commands[1:25]
    for command in staged:
        assert "#" in command[-2] and "/inputs/" in command[-1]


def test_duplicate_job_stops_before_any_remote_reads_or_mutation(tmp_path, monkeypatch, launcher):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/locations/r/jobs/" + plan["job_name"]}]))

    monkeypatch.setattr(launcher.subprocess, "run", command)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda p: pytest.fail("Duplicate job must stop first"))
    monkeypatch.setattr(launcher, "verify_remote_sources", lambda p: pytest.fail("Duplicate job must stop first"))
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(root)
    assert len(calls) == 1 and calls[0][:4] == ["gcloud", "batch", "jobs", "list"]


def test_remote_identity_failure_stops_before_stage(tmp_path, monkeypatch, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        if argv[:4] == ["gcloud", "batch", "jobs", "list"]:
            return SimpleNamespace(stdout="[]")
        assert argv[:3] == ["gcloud", "storage", "cat"]
        return SimpleNamespace(stdout=b"invalid source")

    monkeypatch.setattr(launcher.subprocess, "run", command)
    monkeypatch.setattr(launcher, "verify_bucket_location", lambda p: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda p: None)
    with pytest.raises(ValueError, match="identity changed"):
        launcher.submit_prepared(root)
    assert len(calls) == 2 and not any(command[:3] == ["gcloud", "storage", "cp"] for command in calls)


def test_existing_output_bundle_not_overwritten(tmp_path, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    with pytest.raises(FileExistsError):
        launcher.build_bundle(root)


@pytest.mark.parametrize("metadata", [
    {"location": "US", "location_type": "multi-region"},
    {"location": "US-CENTRAL1", "location_type": "region"},
    {"location": "EUROPE-WEST1", "location_type": "dual-region"},
    {"location": "EUROPE-WEST1"},
])
def test_wrong_bucket_location_stops_before_staging(tmp_path, monkeypatch, launcher, metadata):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="[]" if command[1] == "batch" else json.dumps(metadata))

    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda p: pytest.fail("Wrong bucket must stop first"))
    with pytest.raises(ValueError, match="EUROPE-WEST1"):
        launcher.submit_prepared(root)
    assert len(calls) == 2
    assert calls[-1][:4] == ["gcloud", "storage", "buckets", "describe"]


def test_submission_checks_region_prefix_and_source_before_writes(tmp_path, monkeypatch, launcher):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    events = []

    def run(command, **kwargs):
        events.append(command)
        if command[:4] == ["gcloud", "batch", "jobs", "list"]:
            return SimpleNamespace(stdout="[]")
        if command[:4] == ["gcloud", "storage", "buckets", "describe"]:
            return SimpleNamespace(stdout=json.dumps({"location": "EUROPE-WEST1", "location_type": "region"}))
        return SimpleNamespace()

    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda p: events.append("empty"))
    monkeypatch.setattr(launcher, "verify_remote_sources", lambda p: events.append("sources"))
    assert launcher.submit_prepared(root) == plan
    assert events[2:4] == ["empty", "sources"]
    assert events[4:] == plan["commands"]


@pytest.mark.parametrize("returncode,stdout,stderr", [
    (0, "gs://bucket/existing", ""), (1, "", "Permission denied"), (2, "", "network error"),
])
def test_output_prefix_check_fails_closed(monkeypatch, launcher, returncode, stdout, stderr):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=returncode, stdout=stdout, stderr=stderr))
    with pytest.raises((RuntimeError, ValueError)):
        launcher.verify_empty_prefix({"uri": "gs://bucket/run"})


@pytest.fixture
def downloader():
    path = Path(__file__).resolve().parents[1] / "tools/download_checkpoint_round_robin_analysis.py"
    spec = importlib.util.spec_from_file_location("round_robin_downloader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_downloader_requests_only_receipted_analysis(tmp_path, monkeypatch, downloader):
    from hashlib import sha256
    contents = {name: ("summary " + name).encode() for name in downloader.cloud.DOWNLOAD_FILES
                if name != "completion.json"}
    receipt = dict(experiment=downloader.cloud.EXPERIMENT, final_publication_complete=True,
        status="COMPLETE", artifacts=[dict(name=name, bytes=len(raw), sha256=sha256(raw).hexdigest())
            for name, raw in contents.items()] + [dict(name="paired_scores.jsonl", bytes=100_000_000,
                                                       sha256="0" * 64)])
    contents["completion.json"] = json.dumps(receipt).encode()
    requested = []

    def run(command, **kwargs):
        name = command[-2].rsplit("/", 1)[-1]
        requested.append(name)
        Path(command[-1]).write_bytes(contents[name])

    monkeypatch.setattr(downloader.subprocess, "run", run)
    output = tmp_path / "reports"
    result = downloader.download("hulhe-p200-p320-round-robin-test", output)
    assert set(requested) == set(downloader.cloud.DOWNLOAD_FILES)
    assert requested[0] == "completion.json"
    assert {p.name for p in output.iterdir()} == set(downloader.cloud.DOWNLOAD_FILES)
    assert not result["raw_journal_downloaded"]


def test_downloader_rejects_changed_report(tmp_path, monkeypatch, downloader):
    receipt = dict(experiment=downloader.cloud.EXPERIMENT, final_publication_complete=True,
        status="INCOMPLETE_TIME_LIMIT", artifacts=[dict(name="report.json", bytes=2, sha256="0" * 64)])

    def run(command, **kwargs):
        Path(command[-1]).write_text(json.dumps(receipt) if command[-2].endswith("completion.json") else "{}")

    monkeypatch.setattr(downloader.subprocess, "run", run)
    with pytest.raises(ValueError, match="checksum"):
        downloader.download("hulhe-p200-p320-round-robin-test", tmp_path / "reports")
    assert list((tmp_path / "reports").iterdir()) == []
