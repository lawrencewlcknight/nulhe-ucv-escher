"""Shared preparation, isolated scoring and paired reporting on Google Batch."""
import argparse
import json
from pathlib import Path
import re
import time
import traceback

import numpy as np
import torch

from . import combined_engineering as eng
from . import range_v2_fo2 as match
from . import range_v2_prepare as prep
from .advanced_fo2_cloud import storage, prepare_source, verify_inputs
from .advanced_fo2_protocol import DEFAULT_BUCKET, ORIGINAL_URI, source_spec
from .advanced_fo2_replication import verify_opponent
from .checkpointing import sha256_file
from .combined_checks import fixture, preflight
from .combined_oracle import CombinedOracle
from .combined_fo2_cloud import _run
from .combined_fo2_match import cgroup_peak_bytes
from .fo2_setup import bridge_fingerprint, prepare as prepare_fo2, verify_build
from .range_dcfr_search import DiscountedTurn
from .search_beliefs import HANDS
from .range_v2_journal import Journal
from .train import write_json

PREFIX = {stage: "hulhe-p320-range-"+stage+"-" for stage in ("prepare", *match.ARMS, "both")}
EVALUATION_MACHINE = "c4-highcpu-48"
MEMORY_MIB = {eng.MACHINE: 180000, EVALUATION_MACHINE: 90000}

# The archived preparation also hashed the VM and match reporting drivers.
# Pin both historical drivers while checking all other files
# (including the trained policy, solvers and model code) against the current run.
ARCHIVED_PREPARATION = "hulhe-p320-range-prepare-20261230-125859"
ARCHIVED_MODELS_SHA256 = "76490d17b8eeb383e4b142598c2d808f2d961346e311e5639a1fd53a476e923b"
ARCHIVED_DRIVER_SHA256 = "17cd99dd2872e5a7d416e0ba55539578da4bb0af274f5a3048b8049d01027d0a"
ARCHIVED_MATCH_SHA256 = "6637341b55a45e98704988c5b327ba1f58da65fc6ad438cf2a1a1ce139269934"


def implementation():
    pkg = Path(__file__).parent
    names = set(eng.identity()["implementation"])
    for pattern in ("range_*.py", "offline_*.py"):
        names.update(p.name for p in pkg.glob(pattern))
    names.update((*match.NATIVE_SOURCES, "data/range_v2_origin.json", "advanced_fo2_protocol.py",
                  "rebel_public.py", "evaluation_stats.py", "combined_fo2_cloud.py"))
    return {k:sha256_file(pkg/k) for k in sorted(names)}


def verify_discounted(game, blueprint):
    # Exercise the actual eight-thread DCFR library before any expensive work.
    state = fixture(game, "turn_open")
    for _ in range(4):
        state.apply_action(2)
    solver = DiscountedTurn(game, state, np.ones((2,len(HANDS))),
                            CombinedOracle(blueprint, 50000), threads=match.MATCH_THREADS,
                            batch_size=48, average_delay=1)
    try:
        stats = solver.advance(3)
        if (stats["iterations"] != 3 or stats["solver"] != "full48_dcfr_1.5_0_2"
                or len(solver.board_counts) != 48 or set(solver.board_counts.values()) != {3}
                or stats["completed_card_evaluations"] != 144
                or not np.isfinite(solver.root_policy()).all()):
            raise RuntimeError("Incomplete DCFR preflight")
        return dict(threads=match.MATCH_THREADS, solver=stats["solver"], rounds=3, cards=144)
    finally:
        solver.close()


def plan_for(stage, run_name, prepare_run=None, resume_from=None, *, plus8k=False):
    prefix = PREFIX[stage]
    if plus8k:
        if stage not in match.ARMS or prepare_run != ARCHIVED_PREPARATION:
            raise ValueError("The extension requires the original frozen preparation and one scoring arm")
        prefix += "plus8k-"
    elif any(name and name.startswith(prefix+"plus8k-") for name in (run_name, resume_from)):
        raise ValueError("Extension names require --plus8k")
    uri = _run(run_name, prefix)
    if (stage in match.ARMS) != bool(prepare_run):
        raise ValueError("Separate scoring jobs require one shared --prepare-run")
    if resume_from == run_name:
        raise ValueError("A recovery must have a new job name")
    reference = DEFAULT_BUCKET+"/"+match.ASSESSMENT
    refs = {f: reference+"/"+f for f in ("report.json","cloud_status.json")}
    if prepare_run:
        source = _run(prepare_run, PREFIX["prepare"])
        refs["preparation-status.json"] = source+"/cloud_status.json"
        refs["models.json"] = source+"/models.json"
    if plus8k:
        for arm, run in match.PRIOR_RUNS.items():
            refs[f"prior-{arm}.json"] = f"{DEFAULT_BUCKET}/{run}/{arm}-deals.json"
    if resume_from:
        refs["recovery.json"] = _run(resume_from, prefix)+"/recovery.json"
    arms = list(match.ARMS) if stage == "both" else [stage] if stage in match.ARMS else []
    machine = EVALUATION_MACHINE if stage in match.ARMS else eng.MACHINE
    inputs = {name:dict(uri=ORIGINAL_URI+"/inputs/"+name, sha256=rec["sha256"])
              for name,rec in source_spec()["files"].items()}
    ids = match.deal_ids(plus8k)
    return dict(stage=stage, run_name=run_name, uri=uri, prepare_run=prepare_run, resume_from=resume_from,
                protocol=match.EXTENSION_PROTOCOL if plus8k else match.PROTOCOL,
                plus8k=plus8k, references=refs, policy_inputs=inputs, arms=arms,
                threads=match.MATCH_THREADS, workers=match.WORKERS, machine=machine,
                memory_mib=MEMORY_MIB[machine],
                first_group=ids.start, groups_per_arm=len(ids), hands_per_arm=2*len(ids), seed=match.REPLICATION_SEED,
                scored_hands=len(arms)*2*len(ids), cumulative_hands_per_arm=2*ids.stop if arms else 0,
                assessment=match.ASSESSMENT,
                assessment_sha256=match.ASSESSMENT_SHA256, engineering_selection=12,
                thread_override=True, bridge=bridge_fingerprint(), implementation=implementation())


def binding(plan, manifest):
    identity = dict(protocol=plan["protocol"], stage=plan["stage"], threads=plan["threads"],
                    seed=plan["seed"], groups=plan["groups_per_arm"], policy=match.POLICY_SHA256,
                    assessment=match.ASSESSMENT_SHA256, implementation=plan["implementation"],
                    bridge=plan["bridge"], preparation=manifest)
    return match.extension_binding(identity) if plan["plus8k"] else identity


def score_binding(plan, manifest):
    original = dict(protocol=match.PROTOCOL, preparation=manifest["run"], models=manifest["files"],
                    bridge=plan["bridge"], policy=match.POLICY_SHA256, seed=match.REPLICATION_SEED,
                    threads=match.MATCH_THREADS, groups=match.GROUPS, machine=plan["machine"])
    return match.extension_binding(original) if plan["plus8k"] else original


def validate_references(plan, inputs):
    design = dict(match.design(inputs), assessment_machine=eng.MACHINE,
                  machine=plan["machine"], memory_mib=plan["memory_mib"])
    manifest = None
    if plan["prepare_run"]:
        # The manifest is uploaded before the final integrity checks. Only the
        # completion record commits the preparation for use in a paid match.
        status = json.loads((inputs/"preparation-status.json").read_text())
        if (status.get("status") != "COMPLETE" or status.get("stage") != "prepare"
                or status.get("protocol") != match.PROTOCOL
                or status.get("run") != plan["prepare_run"]
                or status.get("output_uri") != DEFAULT_BUCKET+"/"+plan["prepare_run"]
                or status.get("source_preserved") is not True or status.get("scored_hands") != 0
                or status.get("models_sha256") != sha256_file(inputs/"models.json")):
            raise ValueError("Expected a completed, verified shared preparation")
        manifest = json.loads((inputs/"models.json").read_text())
        preparation = dict(plan, stage="prepare", plus8k=False, protocol=match.PROTOCOL,
                           groups_per_arm=match.GROUPS)
        expected = binding(preparation, None)
        if plan["prepare_run"] == ARCHIVED_PREPARATION:
            if status["models_sha256"] != ARCHIVED_MODELS_SHA256:
                raise ValueError("Unexpected archived preparation manifest")
            expected["implementation"] = {**plan["implementation"], "range_v2_cloud.py": ARCHIVED_DRIVER_SHA256,
                                           "range_v2_fo2.py": ARCHIVED_MATCH_SHA256}
        if (manifest["status"] != "FROZEN" or manifest["run"] != plan["prepare_run"]
                or manifest["binding"] != expected
                or set(manifest["files"]) != set(prep.MODELS)
                or any(not re.fullmatch("[0-9a-f]{64}", v) for v in manifest["files"].values())):
            raise ValueError("Incompatible shared preparation")
    if plan["plus8k"]:
        common = score_binding(plan, manifest)
        for arm in match.ARMS:
            prior = json.loads((inputs/f"prior-{arm}.json").read_text())
            match.prior_rows(prior, arm, common)
        sample = design["match"]
        sample.update(first_group=plan["first_group"], groups=plan["groups_per_arm"],
                      hands_per_arm=plan["hands_per_arm"], prior_runs=match.PRIOR_RUNS,
                      cumulative_hands_per_arm=plan["cumulative_hands_per_arm"],
                      projected_hours_per_arm=sample["projected_hours_per_arm"]*match.EXTRA_GROUPS/match.GROUPS)
        design["protocol"] = plan["protocol"]
    if plan["resume_from"]:
        index = json.loads((inputs/"recovery.json").read_text())
        if (index["uri"] != DEFAULT_BUCKET+"/"+plan["resume_from"]
                or index["binding"] != binding(plan, manifest) or not index["parts"]):
            raise ValueError("Refusing incompatible recovery journal")
    return design, manifest


def stage_models(plan, manifest, root, build):
    verify_opponent(manifest["opponent"], build)
    for name in (*prep.SHARED, plan["stage"]+".npz"):
        path = root/name
        storage("cp", DEFAULT_BUCKET+"/"+manifest["run"]+"/models/"+name, path)
        if sha256_file(path) != manifest["files"][name]:
            raise ValueError("Scoring model checksum mismatch")


def render(report):
    lines = ["# Wide P320 Range/DCFR v2 against Fell Omen 2", "",
             "Eight threads per decision and six simultaneous matches per VM.",
             "The engineering assessment selected twelve threads. This study uses the requested eight."]
    if not report["agents"]:
        m = report["preparation_metrics"]
        cal = m["calibration"]
        lines += ["", f"Shared preparation `{report['run']}` finished with Wide P320 frozen.",
                  "No scored hands were played. Both evaluation jobs require a separate launch.",
                  "", "## Held-out range predictions", "",
                  "Lower Jensen–Shannon divergence means a closer match to the teacher.",
                  "Each row uses its own reference and test positions.", "",
                  "| Model | Positions | Reference | Fitted |",
                  "|---|---:|---:|---:|"]
        for label, key in (("V1", "v1_holdout"), ("General v2", "general_holdout")):
            row = m[key]
            lines.append(f"| {label} | {row['positions']:,} | {row['baseline_js']:.6f} | {row['learned_js']:.6f} |")
        lines += ["", f"V1 validation {'passed' if m['v1_validation'] else 'did not pass'}. "
                  f"The selected V1 weight was {m['v1_weight']:.3f}.",
                  "General v2 " + ("uses the fitted adjustment." if m["general_adjustment"]
                                   else "retained the reference in every context."),
                  "Preflop continuation correction " + ("active." if m["preflop_correction"] else "inactive."),
                  f"The restricted preflop game had NashConv of {m['preflop_nashconv_bb']:.6f} bb.",
                  "", "## FO2 calibration", "",
                  f"Fit on {cal['fit_hands']:,} hands and selected scale {cal['scale']:.2f} "
                  f"on {cal['tuning_hands']:,} separate hands.",
                  f"On {cal['held_out_hands']:,} audit hands the specialist's mean log likelihood gain "
                  f"over general was {cal['mean_gain_nats_per_hand']:+.6f} nats per hand.",
                  "Positive values indicate better prediction of FO2 actions. Playing strength remains untested."]
    else:
        hands = next(iter(report["agents"].values()))["hands"]
        lines += ["", f"Each evaluated agent played {hands:,} new hands across {hands//2:,} duplicate deals.",
                  "Intervals are exploratory and use the seat average for each deal.", "",
                  "| Outcome | bb/100 | 95% interval |", "|---|---:|---:|"]
        for name, result in report["results"].items():
            lo, hi = result["interval"]
            lines.append(f"| {name} | {result['bb_per_100']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        for name, agent in report["agents"].items():
            if "pooled" in agent:
                pooled = agent["pooled"]
                score = pooled["result"]
                lo, hi = score["interval"]
                lines += ["", f"Including the original sample, {name} scored {score['bb_per_100']:+.3f} "
                          f"bb/100 over {pooled['hands']:,} hands (descriptive 95% interval "
                          f"[{lo:+.3f}, {hi:+.3f}])."]
        if not all(v["complete_search"] for v in report["agents"].values()):
            lines += ["", "At least one agent had no accepted search on a required street."]
    if not report["adjustment_applied"]:
        lines += ["", "The held-out tuning step selected no active FO2 adjustment. "
                  "The specialist has the same policy as the general agent."]
    return "\n".join(lines)+"\n"


def run_cloud(workspace, stage, run_name, **options):
    plan = plan_for(stage, run_name, **options)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    uri = plan["uri"]
    start = time.monotonic()
    state = dict(run=run_name, stage=stage, output_uri=uri, protocol=plan["protocol"],
                 machine=plan["machine"], memory_mib=plan["memory_mib"])

    def publish(name, value=None):
        if value is not None:
            write_json(root/name, value)
        storage("cp", root/name, uri+"/"+name)

    def progress(step, **fields):
        publish("cloud_status.json", dict(state, status=step, elapsed_seconds=time.monotonic()-start,
                                          cgroup_peak_bytes=cgroup_peak_bytes(), **fields))

    try:
        progress("PREPARING")
        inputs = root/"inputs"
        checkpoint = prepare_source(inputs, uri+"/inputs")
        for name in plan["references"]:
            storage("cp", uri+"/inputs/"+name, inputs/name)
        design, manifest = validate_references(plan, inputs)
        publish("design.json", dict(design, stage=stage, run=run_name, arms=plan["arms"]))
        identity = binding(plan, manifest)
        publish("binding.json", identity)
        torch.set_num_threads(1)
        game = eng.SearchGame()
        blueprint = eng.LoadedHULHEPolicy(game.engine, checkpoint)
        progress("CHECKING_SOLVERS")
        checks = preflight(game, blueprint, thread_counts=(match.MATCH_THREADS,))
        checks["discounted_turn"] = verify_discounted(game, blueprint)
        assets = root/"fo2"
        build = prepare_fo2(assets)
        publish("preflight.json", dict(checks, opponent=build, dcfr_kernel=plan["implementation"]["range_dcfr_kernel.cpp"]))
        journal = Journal(root, assets, checkpoint, uri, identity, progress)
        if plan["resume_from"]:
            journal.restore(DEFAULT_BUCKET+"/"+plan["resume_from"], sha256_file(inputs/"recovery.json"))
        if manifest is None:
            record = prep.fit_all(journal, game, blueprint, publish)
            for name in prep.MODELS:
                storage("cp", journal.work/name, uri+"/models/"+name)
            manifest = dict(run=run_name, status="FROZEN", binding=identity, opponent=build, **record)
            publish("models.json", manifest)
        else:
            stage_models(plan, manifest, journal.work, build)
        common = score_binding(plan, manifest)
        compact = {}
        for arm in plan["arms"]:
            records = journal.batch(arm, plan["groups_per_arm"], start=plan["first_group"])
            prior = json.loads((inputs/f"prior-{arm}.json").read_text()) if plan["plus8k"] else None
            compact[arm] = match.compact(arm, records, common, prior=prior)
            publish(arm+"-deals.json", compact[arm])
        agents = {k:v["report"] for k,v in compact.items()}
        results = {k:v["result"] for k,v in agents.items()}
        if len(agents) == 2:
            paired = match.compare_files(compact["general"], compact["specialist"])
            publish("comparison.json", paired)
            results = paired["results"]
        verify_inputs(inputs)
        if verify_build(assets) != build:
            raise ValueError("FO2 build changed")
        files = prep.MODELS if not plan["prepare_run"] else (*prep.SHARED, stage+".npz")
        for name in files:
            if sha256_file(journal.work/name) != manifest["files"][name]:
                raise ValueError("A frozen model changed")
        report = dict(status="COMPLETE", run=run_name, stage=stage, binding=common,
                      machine=plan["machine"], memory_mib=plan["memory_mib"], cgroup_peak_bytes=cgroup_peak_bytes(),
                      scored_hands=plan["scored_hands"], agents=agents, results=results,
                      cumulative_hands_per_arm=plan["cumulative_hands_per_arm"],
                      adjustment_applied=manifest["calibration"]["adjustment_applied"],
                      preparation_metrics={key:manifest[key] for key in (
                          "v1_weight","v1_validation","v1_holdout","general_holdout",
                          "general_adjustment","preflop_correction",
                          "preflop_nashconv_bb","calibration")})
        publish("report.json", report)
        (root/"summary.md").write_text(render(report))
        publish("summary.md")
        progress("COMPLETE", report_sha256=sha256_file(root/"report.json"), source_preserved=True,
                 models_sha256=sha256_file((inputs if plan["prepare_run"] else root)/"models.json"),
                 scored_hands=plan["scored_hands"])
        return report
    except Exception:
        progress("FAILED", error=traceback.format_exc())
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True)
    p.add_argument("--stage", choices=PREFIX, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--prepare-run")
    p.add_argument("--plus8k", action="store_true")
    p.add_argument("--resume-from")
    run_cloud(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
