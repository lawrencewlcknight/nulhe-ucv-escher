"""Offline integration tests for preparing and scoring Wide P320 Range v2."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from hulhe_escher import range_v2_cloud as cloud
from hulhe_escher import range_v2_fo2 as match
from hulhe_escher import range_v2_journal as journal
from hulhe_escher import range_v2_prepare as prep
from hulhe_escher import range_v2_workers as workers
from hulhe_escher.checkpointing import sha256_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import launch_wide_p320_range_v2_fo2 as launcher
from compare_range_v2_fo2 import compare


def run(stage):
    return cloud.PREFIX[stage]+"test"


@pytest.mark.parametrize("stage,hands", [("prepare",0),("both",8000),("general",4000),("specialist",4000)])
def test_launcher_all_modes_no_external_services(tmp_path, stage, hands):
    folder = tmp_path/stage
    launcher.build_bundle(folder, stage=stage, run_name=run(stage),
                          prepare_run=run("prepare") if stage in match.ARMS else None)
    plan = launcher.validate_prepared(folder)
    assert plan["scored_hands"] == hands
    assert plan["threads"] == 8 and plan["workers"] == 6
    assert plan["engineering_selection"] == 12 and plan["thread_override"]
    assert plan["region"] == "us-central1" and plan["bucket_region"] == "europe-west1"
    assert not any(k.endswith((".npz", ".pkl", ".log", ".zip")) for k in plan["analysis_files"])
    job = json.loads((folder/"job.json").read_text())
    machine, memory = (("c4-highcpu-48", 90000) if stage in match.ARMS else ("c4-standard-48", 180000))
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == plan["machine"] == machine
    task = job["taskGroups"][0]["taskSpec"]
    assert "maxRunDuration" not in task and task["computeResource"]["cpuMilli"] == 48000
    assert task["computeResource"]["memoryMib"] == plan["memory_mib"] == memory
    assert task["maxRetryCount"] == 0
    subprocess.run(["bash","-n",str(folder/"batch.sh")], check=True)
    assert "hulhe_escher.range_v2_cloud" in (folder/"batch.sh").read_text()
    (folder/"batch.sh").write_text("echo changed")
    with pytest.raises(ValueError):
        launcher.validate_prepared(folder)


def test_assessment_records_override_uses_eight_thread_timings(tmp_path, monkeypatch):
    records = [dict(street=s, threads=t, seconds=sec) for t,sec in ((12,54.), (8,58.)) for s in (2,3)]
    data = dict(records=records, layouts={"8":dict(workers=6, fallbacks=0, eligible=False)})
    (tmp_path/"report.json").write_text(json.dumps(data))
    digest = sha256_file(tmp_path/"report.json")
    monkeypatch.setattr(match, "ASSESSMENT_SHA256", digest)
    monkeypatch.setattr(match.engineering, "qualified_threads", lambda report:12)
    status = dict(protocol=match.engineering.ASSESSMENT, status="COMPLETE", source_preserved=True,
                  selected_threads=12, report_sha256=digest, output_uri=match.DEFAULT_BUCKET+"/"+match.ASSESSMENT)
    (tmp_path/"cloud_status.json").write_text(json.dumps(status))
    result = match.design(tmp_path)
    assert result["thread_decision"]["qualified_threads"] == 12
    assert result["search"]["solver_threads"] == 8 and result["workers"] == 6
    assert result["match"]["projected_hours_per_arm"] == pytest.approx(58*(15315+12472)/5/3600/6)
    (tmp_path/"report.json").write_text("{}")
    with pytest.raises(ValueError):
        match.design(tmp_path)


def test_separate_agent_requires_correct_preparation():
    for arm in match.ARMS:
        with pytest.raises(ValueError):
            cloud.plan_for(arm, run(arm))
        with pytest.raises(ValueError):
            cloud.plan_for(arm, run(arm), run("general"))
        with pytest.raises(ValueError):
            cloud.plan_for(arm, run(arm), run("prepare"), run(arm))


@pytest.mark.parametrize("stamp,plus8k", [(None, False), ("20261231-140000", False), ("20270102-160000", True)])
def test_prepare_default_then_concurrent_submission(tmp_path, monkeypatch, stamp, plus8k):
    first = tmp_path/"first"
    prep_run = cloud.ARCHIVED_PREPARATION if plus8k else run("prepare")
    launcher.main(["--run-name", prep_run, "--output", str(first)])
    plan = launcher.validate_prepared(first)
    assert plan["arms"] == [] and plan["scored_hands"] == 0
    folder = tmp_path/"pair"
    extra = ["--evaluation-stamp", stamp] if stamp else []
    if plus8k:
        extra.append("--plus8k")
    launcher.main(["--stage", "evaluate", "--prepare-run", prep_run, "--output", str(folder), *extra])
    jobs = launcher.prepared_jobs(folder)
    suffix = ("plus8k-" if plus8k else "")+(stamp or "test")
    assert [p["job_name"] for _, p in jobs] == [cloud.PREFIX[arm]+suffix for arm in match.ARMS]
    for _, p in jobs:
        assert p["machine"] == "c4-highcpu-48" and p["memory_mib"] == 90000
        assert p["prepare_run"] == prep_run and p["scored_hands"] == (8000 if plus8k else 4000)
        assert p["seed"] == plan["seed"] == 12133202
        assert p["references"]["models.json"] == plan["uri"]+"/models.json"
        assert p["references"]["preparation-status.json"] == plan["uri"]+"/cloud_status.json"
    downloads, checked, staged, submitted = [], [], [], []
    barrier = Barrier(2, timeout=10)
    def download(cmd, check):
        assert cmd[:3] == ["gcloud","storage","cp"] and check
        downloads.append(cmd[3])
    def stage(path, p, inputs):
        assert checked == list(match.ARMS)
        staged.append(p["stage"])
    def submit(path, p):
        assert staged == list(match.ARMS)
        barrier.wait()
        submitted.append(p["stage"])
    monkeypatch.setattr(launcher, "verify_cloud_destination", lambda *a, **kw:None)
    monkeypatch.setattr(launcher.subprocess, "run", download)
    monkeypatch.setattr(launcher, "validate_references", lambda p, d:checked.append(p["stage"]))
    monkeypatch.setattr(launcher, "stage_inputs", stage)
    monkeypatch.setattr(launcher, "submit_job", submit)
    launcher.main(["--output", str(folder), "--submit-prepared"])
    assert downloads == list(jobs[0][1]["references"].values())
    assert sorted(submitted) == list(match.ARMS)

    # A stale bundle for the second arm must block the first one too.
    (folder/"specialist"/"batch.sh").write_text("false")
    with pytest.raises(ValueError, match="Bundle differs"):
        launcher.submit(folder)
    assert sorted(submitted) == list(match.ARMS)


def test_replacement_names_keep_preparation_and_reject_original_timestamp():
    for stamp in ("20261230-125859", "20261231", "20261331-120000", "retry"):
        with pytest.raises(ValueError):
            launcher.evaluation_options(cloud.ARCHIVED_PREPARATION, stamp)
    for opts in launcher.evaluation_options(cloud.ARCHIVED_PREPARATION, "20261231-140000"):
        plan = cloud.plan_for(**opts)
        assert plan["run_name"] == cloud.PREFIX[plan["stage"]]+"20261231-140000"
        assert plan["prepare_run"] == cloud.ARCHIVED_PREPARATION
        assert not plan["resume_from"] and plan["groups_per_arm"] == 2000


def test_extension_pair_uses_frozen_models_and_new_ids(tmp_path):
    prep_run, stamp = cloud.ARCHIVED_PREPARATION, "20270102-011234"
    output = tmp_path/"extension"
    launcher.main(["--stage", "evaluate", "--plus8k", "--prepare-run", prep_run,
                   "--evaluation-stamp", stamp, "--output", str(output)])
    jobs = launcher.prepared_jobs(output)
    assert [p["stage"] for _,p in jobs] == list(match.ARMS)
    for directory, plan in jobs:
        arm = plan["stage"]
        assert plan["job_name"] == f"hulhe-p320-range-{arm}-plus8k-{stamp}"
        assert plan["prepare_run"] == prep_run and plan["protocol"] == match.EXTENSION_PROTOCOL
        assert plan["groups_per_arm"] == 4000 and plan["first_group"] == 2000
        assert plan["scored_hands"] == 8000 and plan["cumulative_hands_per_arm"] == 12000
        assert plan["seed"] == 12133202 and plan["workers"] == 6 and plan["threads"] == 8
        assert plan["machine"] == "c4-highcpu-48" and plan["memory_mib"] == 90000
        assert "--plus8k" in (directory/"batch.sh").read_text()
        assert "maxRunDuration" not in json.loads((directory/"job.json").read_text())["taskGroups"][0]["taskSpec"]
        for name, run_name in match.PRIOR_RUNS.items():
            assert plan["references"][f"prior-{name}.json"] == f"{match.DEFAULT_BUCKET}/{run_name}/{name}-deals.json"
        with pytest.raises(ValueError, match="plus8k"):
            cloud.plan_for(arm, plan["run_name"], prep_run)
        with pytest.raises(ValueError, match="original frozen"):
            cloud.plan_for(arm, plan["run_name"], run("prepare"), plus8k=True)
        with pytest.raises(ValueError, match="plus8k"):
            cloud.plan_for(arm, plan["run_name"], prep_run, match.PRIOR_RUNS[arm], plus8k=True)
    with pytest.raises(ValueError, match="evaluation-stamp"):
        launcher.evaluation_options(prep_run, plus8k=True)


def test_original_preparation_requires_pinned_manifest_and_unchanged_solver(tmp_path, monkeypatch):
    monkeypatch.setattr(match, "design", lambda inputs: {"machine": "c4-standard-48"})
    plan = cloud.plan_for("general", run("general"), cloud.ARCHIVED_PREPARATION)
    expected = dict(cloud.binding(plan, None), stage="prepare")
    expected["implementation"] = {**plan["implementation"], "range_v2_cloud.py": cloud.ARCHIVED_DRIVER_SHA256,
                                  "range_v2_fo2.py": cloud.ARCHIVED_MATCH_SHA256}
    models = tmp_path/"models.json"
    models.write_text(json.dumps(dict(status="FROZEN", run=cloud.ARCHIVED_PREPARATION, binding=expected,
                                      files={name:"a"*64 for name in prep.MODELS})))
    status = dict(run=cloud.ARCHIVED_PREPARATION, stage="prepare", protocol=match.PROTOCOL, status="COMPLETE",
                  output_uri=match.DEFAULT_BUCKET+"/"+cloud.ARCHIVED_PREPARATION, source_preserved=True,
                  scored_hands=0, models_sha256=sha256_file(models))
    (tmp_path/"preparation-status.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="archived preparation manifest"):
        cloud.validate_references(plan, tmp_path)
    monkeypatch.setattr(cloud, "ARCHIVED_MODELS_SHA256", status["models_sha256"])
    design, manifest = cloud.validate_references(plan, tmp_path)
    assert design["machine"] == "c4-highcpu-48" and design["assessment_machine"] == "c4-standard-48"
    assert manifest["binding"] == expected
    assert plan["implementation"]["range_v2_cloud.py"] == sha256_file(Path(cloud.__file__))
    plan["implementation"]["range_dcfr_kernel.cpp"] = "f"*64
    with pytest.raises(ValueError, match="Incompatible shared preparation"):
        cloud.validate_references(plan, tmp_path)


def test_pair_rejects_incomplete_or_changed_preparation(tmp_path, monkeypatch):
    plan = cloud.plan_for("general", run("general"), run("prepare"))
    monkeypatch.setattr(match, "design", lambda inputs: {})
    manifest = dict(status="FROZEN", run=run("prepare"),
                    binding=dict(cloud.binding(plan,None),stage="prepare"),
                    files={name:"a"*64 for name in prep.MODELS})
    models = tmp_path/"models.json"
    models.write_text(json.dumps(manifest))
    status = dict(run=run("prepare"), stage="prepare", protocol=match.PROTOCOL, status="COMPLETE",
                  output_uri=match.DEFAULT_BUCKET+"/"+run("prepare"), source_preserved=True,
                  scored_hands=0, models_sha256=sha256_file(models))
    done = tmp_path/"preparation-status.json"
    for change in (dict(status="FAILED"), dict(status="PREPARING"), dict(source_preserved=False),
                   dict(scored_hands=4000), dict(run="other")):
        done.write_text(json.dumps({**status, **change}))
        with pytest.raises(ValueError, match="completed, verified"):
            cloud.validate_references(plan, tmp_path)
    done.write_text(json.dumps(status))
    assert cloud.validate_references(plan, tmp_path)[1] == manifest
    models.write_text(json.dumps(dict(manifest, v1_weight=.7)))
    with pytest.raises(ValueError, match="completed, verified"):
        cloud.validate_references(plan, tmp_path)


def memory_store(monkeypatch):
    obj = {}
    def copy(cmd, src, dst):
        assert cmd == "cp"
        if str(src).startswith("gs://"):
            Path(dst).write_bytes(obj[src])
        else:
            obj[dst] = Path(src).read_bytes()
    monkeypatch.setattr(journal, "storage", copy)
    monkeypatch.setattr(cloud, "storage", copy)
    return obj


def test_delta_recovery_exact_missing_work_and_binding(tmp_path, monkeypatch):
    store = memory_store(monkeypatch)
    base = match.DEFAULT_BUCKET+"/"+run("prepare")
    def make(name):
        path = tmp_path/name
        path.mkdir()
        return journal.Journal(path, None, None, base+name, {"threads":8}, lambda *a,**kw:None)
    def broken(kind, phase, root, assets, cp, ids):
        (root/"one.npz").write_bytes(b"original")
        yield 1, {"index":1}, ["one.npz"]
        raise RuntimeError("interrupt")
    monkeypatch.setattr(journal, "parallel", broken)
    old = make("old")
    with pytest.raises(RuntimeError, match="interrupt"):
        old.batch("v1", 3)
    newer = make("new")
    digest = sha256_file(old.root/"recovery.json")
    newer.restore(old.uri, digest)
    assert (newer.work/"one.npz").read_bytes() == b"original"
    def finish(kind, phase, root, assets, cp, ids):
        assert ids == [0, 2]
        for i in reversed(ids):
            yield i, {"index":i}, []
    monkeypatch.setattr(journal, "parallel", finish)
    assert newer.batch("v1",3) == [dict(index=i) for i in range(3)]
    corrupt = make("corrupt")
    store[next(k for k in store if k.endswith(".zip"))] = b"bad"
    with pytest.raises(ValueError, match="checksum"):
        corrupt.restore(old.uri, digest)
    with pytest.raises(ValueError):
        journal.local_name("../data.json")


def test_full_preflop_orchestration_with_small_synthetic_prices(tmp_path, monkeypatch):
    from hulhe_escher.search_game import SearchGame
    tree = prep.pre.Tree(SearchGame())
    initial = np.repeat((tree.mask/tree.mask.sum(1, keepdims=True))[:, None], 169, axis=1)
    monkeypatch.setattr(tree, "blueprint", lambda _:initial)
    monkeypatch.setattr(prep.pre, "PHASES", ((1,2), (1,2), (1,2)))
    monkeypatch.setattr(prep.pre, "TEACHERS", 1)
    def batch(kind, count, phase=0, start=0):
        assert kind == "teacher" and phase == start
        return [dict(applied=True)]
    def once(name, fn):
        result, files = fn()
        assert all((tmp_path/f).is_file() for f in files)
        return result
    def fit(folder, n, deadline):
        if n == 2:
            (folder/"continuation.npz").write_bytes(b"accepted")
        return {"accepted":n==2}
    def prices(j, t, kind, phase=0):
        if kind == "showdown":
            return np.zeros((169,169))
        assert (j.work/f"correction-{phase}.npz").exists() == (phase>=1)
        return np.zeros((7,169,169))
    monkeypatch.setattr(prep.continuation, "fit", fit)
    monkeypatch.setattr(prep, "prices", prices)
    stub = SimpleNamespace(work=tmp_path, batch=batch, once=once)
    result, files = prep.fit_preflop(stub, tree, None)
    assert result["active_correction"] and files == ["preflop.npz"]
    assert len(result["refreshes"]) == 3
    tree.validate(tree.load(tmp_path/files[0]))


def row(arm, i):
    return dict(arm=arm, seed=match.REPLICATION_SEED, group_id=i, legs=[i%3, i%2+(arm=="specialist")],
                calibrated=arm=="specialist", preflop=1, updated_ranges=2, adaptations=0,
                decisions=[dict(street=s, seconds=5., cpu_seconds=18., rounds=64, applied=True,
                                cards=64*48 if s==2 else 0) for s in (2,3)])


def test_production_size_summary_pairing_and_model_identity(tmp_path):
    identity = dict(protocol=match.PROTOCOL, threads=8, groups=2000, seed=match.REPLICATION_SEED,
                    models={"v1.npz":"shared"})
    for arm in match.ARMS:
        data = match.compact(arm, [row(arm, i) for i in reversed(range(2000))], identity)
        (tmp_path/arm).write_text(json.dumps(data))
    result = compare(tmp_path/"general", tmp_path/"specialist")
    assert result["hands_per_arm"] == 4000
    assert result["results"]["specialist_minus_general"]["bb_per_100"] == 50
    data["binding"]["models"]["v1.npz"] = "different"
    (tmp_path/"specialist").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="share"):
        compare(tmp_path/"general", tmp_path/"specialist")


def test_extension_pairs_absolute_ids_and_recomputes_pooled_intervals(tmp_path, monkeypatch):
    original = dict(protocol=match.PROTOCOL, threads=8, groups=2000, seed=match.REPLICATION_SEED)
    prior = {arm: match.compact(arm, [row(arm, i) for i in range(2000)], original) for arm in match.ARMS}
    monkeypatch.setattr(match, "PRIOR_SHA256", {arm:hashlib.sha256(
        (json.dumps(data, indent=2)+"\n").encode()).hexdigest() for arm,data in prior.items()})
    binding = match.extension_binding(original)
    agents = []
    for arm in match.ARMS:
        rows = [row(arm, i) for i in reversed(range(2000, 6000))]
        if arm == "specialist":
            for r in rows:
                r["legs"][1] -= 3
        data = match.compact(arm, rows, binding, prior=prior[arm])
        agents.append(data)
        assert data["report"]["hands"] == 8000 and data["report"]["pooled"]["hands"] == 12000
        assert data["deals"][0][0] == 2000 and data["deals"][-1][0] == 5999
        (tmp_path/arm).write_text(json.dumps(data))
    result = compare(tmp_path/"general", tmp_path/"specialist")
    assert result["independent_deals"] == 4000 and result["pooled"]["independent_deals"] == 6000
    assert result["results"]["specialist_minus_general"]["bb_per_100"] == -100
    pooled = result["pooled"]["results"]["specialist_minus_general"]
    expected = match.estimate([.5]*2000 + [-1.]*4000)
    assert pooled["conclusion"] == "descriptive" and pooled["interval"] == expected["interval"]
    assert pooled["bb_per_100"] == -50
    assert data["report"]["pooled"]["result"] == result["pooled"]["results"]["specialist"]
    with pytest.raises(ValueError, match="both Combined"):
        compare(tmp_path/"general", tmp_path/"specialist", tmp_path/"unused")
    with pytest.raises(ValueError, match="exact registered"):
        match.compact(arm, rows[:-1]+[row(arm, 1999)], binding, prior=prior[arm])
    with pytest.raises(ValueError, match="Calibration changed"):
        match.compact(arm, [dict(r, calibrated=False) for r in rows], binding, prior=prior[arm])
    with pytest.raises(ValueError, match="settings"):
        match.prior_rows(prior[arm], arm, dict(binding, models={"different":True}))
    data["prior"]["deals"][0][1] += 1
    with pytest.raises(ValueError, match="original Range"):
        match.compare_files(*agents)


@pytest.fixture
def scored_jobs(tmp_path, monkeypatch):
    # Exercise the complete Batch entry points. Replace only costly dependencies.
    store = memory_store(monkeypatch)
    monkeypatch.setattr(match, "design", lambda inputs: {"workers":6})
    monkeypatch.setattr(cloud, "verify_inputs", lambda p:None)
    monkeypatch.setattr(cloud, "prepare_source", lambda p, uri:p.mkdir())
    monkeypatch.setattr(cloud.eng, "LoadedHULHEPolicy", lambda *a:None)
    monkeypatch.setattr(cloud, "preflight", lambda *args,**opts:{})
    monkeypatch.setattr(cloud, "verify_discounted", lambda *args:{})
    monkeypatch.setattr(cloud, "cgroup_peak_bytes", lambda: 123456)
    fake = {"fingerprint":"fo2", "upstream_commit":"rev"}
    monkeypatch.setattr(cloud, "prepare_fo2", lambda _:fake)
    monkeypatch.setattr(cloud, "verify_build", lambda _:fake)
    fits = []
    def prepare(j, *args):
        fits.append(j.root.name)
        for name in prep.MODELS:
            (j.work/name).write_text(name)
        holdout = dict(positions=123, baseline_js=.04, learned_js=.03)
        return dict(files={n:sha256_file(j.work/n) for n in prep.MODELS}, v1_weight=.5, v1_validation=True,
                    v1_holdout=holdout, general_holdout=holdout,
                    general_adjustment=True, preflop_correction=True, preflop_nashconv_bb=.001,
                    calibration=dict(adjustment_applied=True, scale=.5, fit_hands=3200,
                                     tuning_hands=800, held_out_hands=4000, mean_gain_nats_per_hand=.012))
    monkeypatch.setattr(prep, "fit_all", prepare)
    monkeypatch.setattr(match, "GROUPS", 3)
    def play(arm, phase, root, assets, checkpoint, ids):
        if root.parent.name != "both":
            other = next(k for k in match.ARMS if k != arm)
            assert not (root/(other+".npz")).exists()
        for i in ids:
            yield i, row(arm,i), []
    monkeypatch.setattr(journal,"parallel",play)
    for stage in ("prepare", *match.ARMS):
        parent = run("prepare") if stage in match.ARMS else None
        plan = cloud.plan_for(stage, run(stage), parent)
        for f, uri in plan["references"].items():
            store[plan["uri"]+"/inputs/"+f] = store.get(uri, b"{}")
        result = cloud.run_cloud(tmp_path/stage, stage, run(stage), prepare_run=parent)
        assert result["status"] == "COMPLETE" and result["scored_hands"] == 6*len(plan["arms"])
        status = json.loads(store[plan["uri"]+"/cloud_status.json"])
        design = json.loads(store[plan["uri"]+"/design.json"])
        assert status["cgroup_peak_bytes"] == result["cgroup_peak_bytes"] == 123456
        assert status["machine"] == result["machine"] == design["machine"] == plan["machine"]
        assert result["binding"]["machine"] == plan["machine"]
        assert design["assessment_machine"] == "c4-standard-48"
        if stage == "prepare":
            summary = (tmp_path/stage/"summary.md").read_text()
            assert "No scored hands" in summary and "+0.012000" in summary and "0.030000" in summary
            assert "same policy" in cloud.render(dict(result, adjustment_applied=False))
        if stage in match.ARMS:
            assert fits == ["prepare"] and result["binding"]["preparation"] == run("prepare")
    return store, fits


def test_shared_preparation_and_separate_jobs_with_fake_storage(tmp_path, scored_jobs):
    store, fits = scored_jobs
    assert fits == ["prepare"]
    paired = compare(tmp_path/"general/general-deals.json", tmp_path/"specialist/specialist-deals.json")
    plan = cloud.plan_for("both", run("both"))
    for name in plan["references"]:
        store[plan["uri"]+"/inputs/"+name] = b"{}"
    result = cloud.run_cloud(tmp_path/"both", "both", run("both"))
    assert result["status"] == "COMPLETE" and result["scored_hands"] == 12
    assert result["results"] == paired["results"]
    assert fits == ["prepare", "both"]


def test_extend_both_jobs_with_recovery_and_no_refit(tmp_path, monkeypatch, scored_jobs):
    store, fits = scored_jobs
    monkeypatch.setattr(match, "design", lambda inputs: {"match":{"projected_hours_per_arm":15}})
    monkeypatch.setattr(match, "EXTRA_GROUPS", 6)
    monkeypatch.setattr(match, "PRIOR_RUNS", {arm:run(arm) for arm in match.ARMS})
    monkeypatch.setattr(match, "PRIOR_SHA256", {arm:sha256_file(tmp_path/arm/(arm+"-deals.json"))
                                              for arm in match.ARMS})
    monkeypatch.setattr(cloud, "ARCHIVED_PREPARATION", run("prepare"))
    monkeypatch.setattr(cloud, "ARCHIVED_MODELS_SHA256", sha256_file(tmp_path/"prepare/models.json"))
    monkeypatch.setattr(cloud, "ARCHIVED_DRIVER_SHA256", sha256_file(Path(cloud.__file__)))
    monkeypatch.setattr(cloud, "ARCHIVED_MATCH_SHA256", sha256_file(Path(match.__file__)))
    scheduled = []
    def play(arm, phase, root, assets, checkpoint, ids):
        scheduled.append((arm, ids))
        assert (root/(arm+".npz")).exists()
        if len(scheduled) == 1:
            yield 4, row(arm, 4), []
            raise RuntimeError("interrupt")
        for i in ids:
            yield i, row(arm, i), []
    monkeypatch.setattr(journal, "parallel", play)
    def start(arm, name, resume=None):
        opts = dict(stage=arm, run_name=name, prepare_run=run("prepare"), resume_from=resume, plus8k=True)
        plan = cloud.plan_for(**opts)
        for f, uri in plan["references"].items():
            store[plan["uri"]+"/inputs/"+f] = store.get(uri, b"{}")
        return cloud.run_cloud(tmp_path/name, **opts)
    old = cloud.PREFIX["general"]+"plus8k-interrupted"
    with pytest.raises(RuntimeError, match="interrupt"):
        start("general", old)
    files = []
    for arm in match.ARMS:
        name = cloud.PREFIX[arm]+"plus8k-final"
        result = start(arm, name, old if arm == "general" else None)
        files.append(tmp_path/name/(arm+"-deals.json"))
        assert result["scored_hands"] == 12 and result["cumulative_hands_per_arm"] == 18
        assert "18 hands" in (tmp_path/name/"summary.md").read_text()
        assert json.loads((tmp_path/name/"design.json").read_text())["match"]["projected_hours_per_arm"] == 30
    assert scheduled == [("general", list(range(3,9))), ("general", [3,5,6,7,8]), ("specialist", list(range(3,9)))]
    assert fits == ["prepare"]
    assert compare(*files)["pooled"]["hands_per_arm"] == 18


def test_one_slot_per_cpu_without_splitting_search_teams(monkeypatch):
    monkeypatch.setattr(workers.os,"sched_getaffinity",lambda _:set(range(48)),raising=False)
    monkeypatch.setattr(workers.eng,"allocate_cpu_sets", lambda n,t:[list(range(i*t,(i+1)*t)) for i in range(n)])
    for stage in ("teacher","v1","deals","general","specialist"):
        assert list(map(len,workers.teams(stage))) == [8]*6
    assert workers.teams("calibration") == [[i] for i in range(48)]


def test_small_fit_pipeline_freezes_models_and_reuses_fits(tmp_path, monkeypatch):
    """Keep actual datasets, losses, optimization, model IO and audit ordering at small scale."""
    from hulhe_escher.range_public import PBS
    from hulhe_escher.search_game import SearchGame
    from hulhe_escher.search_beliefs import HAND_INDEX
    from hulhe_escher.range_dcfr_model import Example
    from hulhe_escher.range_v2_study import STYLES, behavioural_rows
    game = SearchGame()
    memory_store(monkeypatch)
    j = journal.Journal(tmp_path, None, None, match.DEFAULT_BUCKET+"/"+run("prepare"), {},
                        lambda *a, **kw:None)
    monkeypatch.setattr(prep.v1, "POSITIONS", 8)
    monkeypatch.setattr(prep.study, "DEALS", 10)
    for key, n in (("FIT", 2), ("TUNE", 1), ("HOLDOUT", 1)):
        monkeypatch.setattr(prep.private, key, n)
    generated = []

    def examples(kind, phase, root, assets, checkpoint, indices):
        generated.append((kind, phase))
        for i in indices:
            if kind == "calibration":
                if phase:
                    assert (root/"specialist.npz").exists()
                name = f"encoded-{i}.npz"
                np.savez(root/name, valid=np.ones(1326, bool), rows=np.full((1,1326,3),1/3,dtype="f"),
                         strength=np.zeros((1,1326),dtype="f"), context=np.array([0]),
                         emission=np.array([[0,1,0]],dtype="f"))
                yield i, dict(index=i, actions=1), [name]
                continue
            s = game.new_initial_state()
            cards = [0, 1, 2, 3, 1, 1, 4, 5, 6, 1, 1, 7+i]
            if i >= 4:
                cards.extend([1, 1, 20+i])
            for move in cards:
                s.apply_action(move)
            pbs = PBS.from_state(s)
            p = np.array(s.decision_view().legal_mask, dtype=float)
            prior = np.tile(p/p.sum(), (1326,1))
            target = behavioural_rows("aggressive", pbs, prior)
            sample = Example(i, pbs, prior, target, HAND_INDEX[s.decision_view().hole_cards])
            if kind == "v1":
                name = f"{i:04}.npz"
                record = dict(index=i, street=pbs.street, applied=True)
            else:
                name = f"deal-{i}-0.npz"
                record = dict(index=i, records=[dict(style=STYLES[i%6], action=1,
                              street=pbs.street, searched=i%6 >= 4)])
            sample.save(root/name)
            yield i, record, [name]
    def preflop(j, tree, policy):
        table = np.repeat((tree.mask/tree.mask.sum(1, keepdims=True))[:, None], 169, axis=1)
        tree.save(j.work/"preflop.npz", table)
        return dict(active_correction=True, final_restricted_game=dict(nashconv_bb=.001)), ["preflop.npz"]
    monkeypatch.setattr(journal, "parallel", examples)
    monkeypatch.setattr(prep, "fit_preflop", preflop)
    result = prep.fit_all(j, game, None, lambda *args:None)
    assert set(result["files"]) == set(prep.MODELS)
    assert result == prep.fit_all(j, game, None, lambda *args:None)
    assert generated == [("v1",0), ("deals",0), ("calibration",0), ("calibration",1)]
    for arm in match.ARMS:
        bundle = workers.load_scoring(game, j.work, arm)
        assert (bundle["predictor"].offsets is not None) == (arm=="specialist")
