"""Local design validation and matched evaluation for the two Wide P320 Range/DCFR agents."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import combined_engineering as engineering
from . import combined_fo2_evaluate as combined
from . import offline_preflop as preflop
from . import range_v2_private as calibration
from .advanced_fo2_evaluate import paired_group
from .advanced_fo2_protocol import (DEFAULT_BUCKET, DEFAULT_PROJECT, DEFAULT_REGION,
                                    BUCKET_REGION, REPLICATION_SEED, POLICY_SHA256)
from .checkpointing import sha256_file
from .combined_search import CombinedSearchConfig
from .evaluation_stats import estimate
from .range_dcfr_model import LARGE_POT, POSITIONS
from .range_v2_policy import OfflineRangeV2Policy
from .range_v2_study import DEALS, STYLES

ASSESSMENT = "hulhe-p320-combined-threads-20261230-104520"
ASSESSMENT_SHA256 = "4a51fbf2c0f4b3796d7d4004c0a5779c430277b4d2d92a1b1ab393ed2aa457a5"
ARMS = ("general", "specialist")
GROUPS = 2000
EXTRA_GROUPS = 4000
MATCH_THREADS = 8
WORKERS = engineering.CPUS // MATCH_THREADS
PROTOCOL = "wide_p320_range_v2_fo2_v2"
EXTENSION_PROTOCOL = "wide_p320_range_v2_fo2_plus8k_v1"
PRIOR_RUNS = {arm: f"hulhe-p320-range-{arm}-20261231-130606" for arm in ARMS}
PRIOR_SHA256 = {
    "general": "9325588a85b28dc69c6e549c5dcfb973ff0d4840a9863e9f35152839d0347bfa",
    "specialist": "a20d9493ec7aa02fe7ac4d8a1e7628e443fc697313562d9d60a5ee02cb1eef68",
}
NATIVE_SOURCES = ("combined_kernel.cpp", "parallel_kernel.cpp", "range_dcfr_kernel.cpp")


def deal_ids(plus8k):
    """Absolute IDs also determine the deck and both seats' random streams."""
    return range(GROUPS, GROUPS + EXTRA_GROUPS) if plus8k else range(GROUPS)


def design(folder):
    """Recompute the qualification using every lane, then bind the match to its report."""
    folder = Path(folder)
    status = json.loads((folder/"cloud_status.json").read_text())
    report = folder/"report.json"
    if (status.get("output_uri") != DEFAULT_BUCKET+"/"+ASSESSMENT
            or status.get("protocol") != engineering.ASSESSMENT
            or status.get("status") != "COMPLETE" or status.get("source_preserved") is not True
            or status.get("report_sha256") != ASSESSMENT_SHA256 or sha256_file(report) != ASSESSMENT_SHA256):
        raise ValueError("Unverified thread assessment")
    result = json.loads(report.read_text())
    reference = engineering.qualified_threads(result)
    if status.get("selected_threads") != reference or reference != 12:
        raise ValueError("Inconsistent engineering selection")
    layout = result["layouts"][str(MATCH_THREADS)]
    if layout["workers"] != WORKERS or layout["fallbacks"]:
        raise ValueError("Incomplete eight-thread engineering assessment")
    times = [r for r in result["records"] if r["threads"] == MATCH_THREADS]
    # Preserve the original projection method but use the actual eight-thread
    # latencies and the six simultaneous matches requested for this study.
    seconds = sum(count * median(x["seconds"] for x in times if x["street"] == street)
                  for street, count in ((2, 15315), (3, 12472)))
    package = Path(__file__).parent
    origin = json.loads((package/"data/range_v2_origin.json").read_text())
    if sha256_file(package/NATIVE_SOURCES[-1]) != origin["inputs"]["combined_kernel.cpp"]:
        raise ValueError("Expected the archived P368 Range/DCFR kernel")
    return dict(protocol=PROTOCOL, assessment=ASSESSMENT,
        assessment_sha256=ASSESSMENT_SHA256, policy_sha256=POLICY_SHA256,
        machine=engineering.MACHINE, workers=WORKERS,
        thread_decision=dict(qualified_threads=reference, threshold=engineering.THRESHOLD,
            requested_threads=MATCH_THREADS, user_override=True, tested_layout=layout),
        project=DEFAULT_PROJECT, region=DEFAULT_REGION, bucket=DEFAULT_BUCKET,
        bucket_region=BUCKET_REGION, search=asdict(CombinedSearchConfig(solver_threads=MATCH_THREADS)),
        preflop=dict(phases=preflop.PHASES, teachers=preflop.TEACHERS, runouts=preflop.BOARDS,
                     showdown_samples=preflop.SHOWDOWNS, classes=preflop.N),
        general=dict(v1_positions=POSITIONS, v2_deals=DEALS, styles=STYLES, large_pot_chips=LARGE_POT),
        calibration=dict(seed=calibration.CALIBRATION_SEED, fit=calibration.FIT,
                         tune=calibration.TUNE, holdout=calibration.HOLDOUT),
        match=dict(arms=ARMS, seed=REPLICATION_SEED, first_group=0, groups=GROUPS,
                   hands_per_arm=2*GROUPS, free_fold="check",
                   projected_hours_per_arm=seconds*GROUPS/(3600*WORKERS*combined.GROUPS)))


class TimedOfflinePolicy(combined.TimedPolicy, OfflineRangeV2Policy):
    """Use the same watchdog and per-decision diagnostics as the Combined control."""


def candidate_group(game, blueprint, opponent, threads, arm, group_id, *, tree, profile, predictor):
    if arm not in ARMS or (predictor.offsets is not None) != (arm == "specialist"):
        raise ValueError("Wrong predictor for the selected arm")
    if threads != MATCH_THREADS:
        raise ValueError("The Range v2 study requires eight threads per decision")
    if type(group_id) is not int or not 0 <= group_id < GROUPS + EXTRA_GROUPS:
        raise ValueError("Deal outside the registered sample")
    events, players = [], []

    def factory(game, blueprint, config, seed):
        settings = CombinedSearchConfig(solver_threads=threads, seed=seed)
        player = TimedOfflinePolicy(game, blueprint, settings, predictor, tree, profile)
        player.events = events
        players.append(player)
        return player

    raw = paired_group(game, blueprint, opponent, factory, {}, seed=REPLICATION_SEED,
                       phase="confirmatory", group_id=group_id, search_only=True)
    d = raw["diagnostics"]
    if (not raw["complete"] or len(players) != 2 or
            len(events) != sum(d.get(f"street_{s}_decisions", 0) for s in (2, 3))
            or d.get("offline_exact", 0) != d.get("street_0_decisions", 0)):
        raise RuntimeError("Incomplete match or unexpected preflop policy")
    row = dict(group_id=group_id, arm=arm, seed=raw["seed"], legs=raw["legs"]["search"],
               decisions=events, adaptations=raw["adaptations"]["search"],
               preflop=d.get("offline_exact", 0), search_decisions=raw["search_decisions"],
               updated_ranges=sum(len(p.beliefs.updates) for p in players),
               calibrated=bool(predictor.offsets is not None and predictor.offsets.any()))
    combined.validate_rows([row])
    return row


def _scores(rows, name, ids):
    if combined.validate_rows(rows) != set(ids):
        raise ValueError("Expected the exact registered set of paired deals")
    if any(row.get("arm", "combined") != name for row in rows):
        raise ValueError("Mismatched evaluation arm")
    return np.array([np.mean(row["legs"]) for row in sorted(rows, key=lambda r: r["group_id"])])


def comparison(general, specialist, control=None, *, ids=None):
    """Fixed exploratory sample. Compute uncertainty over complete, seat-swapped deals."""
    ids = range(GROUPS) if ids is None else ids
    scores = {k: _scores(rows, k, ids) for k, rows in zip(ARMS, (general, specialist))}
    if any(row.get("calibrated") is not False for row in general):
        raise ValueError("Contaminated general control")
    active = {r["calibrated"] for r in specialist}
    if len(active) != 1:
        raise ValueError("Inconsistent specialist calibration")
    if control is not None:
        combined.validate_rows(control)
        scores["combined"] = _scores([r for r in control if r["group_id"] in ids], "combined", ids)
        scores["general_minus_combined"] = scores["general"] - scores["combined"]
        scores["specialist_minus_combined"] = scores["specialist"] - scores["combined"]
    scores["specialist_minus_general"] = scores["specialist"] - scores["general"]
    results = {}
    for key, values in scores.items():
        results[key] = dict(estimate(values), confirmatory=False, conclusion="exploratory")
    return dict(hands_per_arm=2*len(ids), independent_deals=len(ids), calibrated=active.pop(),
                unit="bb/100", results=results)


def arm_report(arm, rows, *, ids=None):
    """Pair outcomes first, then form exploratory intervals across independent decks."""
    ids = range(GROUPS) if ids is None else ids
    scores = _scores(rows, arm, ids)
    active = {r["calibrated"] for r in rows}
    if len(active) != 1 or (arm == "general" and active != {False}):
        raise ValueError("Inconsistent calibration flags")
    metrics = {}
    for street, key in ((2, "turn"), (3, "river")):
        events = [event for r in rows for event in r["decisions"] if event["street"] == street]
        applied = sum(e["applied"] for e in events)
        metrics[key] = dict(decisions=len(events), searched=applied, fallbacks=len(events)-applied,
                            rounds=sum(e["rounds"] for e in events),
                            seconds=sum(e["seconds"] for e in events),
                            cards=sum(e["cards"] for e in events))
    return dict(arm=arm, hands=2*len(ids), calibrated=active.pop(),
                complete_search=all(m["searched"] for m in metrics.values()),
                result=dict(estimate(scores), confirmatory=False, conclusion="exploratory"),
                metrics=metrics, preflop_decisions=sum(r["preflop"] for r in rows),
                opponent_range_updates=sum(r["updated_ranges"] for r in rows),
                fo2_free_fold_adaptations=sum(r["adaptations"] for r in rows))


def extension_binding(original):
    """Identify one common extension stream and its exact two predecessor files."""
    return dict(original, protocol=EXTENSION_PROTOCOL, first_group=GROUPS, groups=EXTRA_GROUPS,
                prior_runs=PRIOR_RUNS, prior_sha256=PRIOR_SHA256)


def _compact_rows(data, arm, ids):
    summary = data["report"]
    if summary["arm"] != arm or summary["hands"] != 2*len(ids):
        raise ValueError("Unexpected arm or hand count")
    records = [dict(group_id=i, seed=REPLICATION_SEED, legs=[a,b], decisions=[], arm=arm,
                    calibrated=summary["calibrated"]) for i,a,b in data["deals"]]
    check = estimate(_scores(records, arm, ids))
    if not np.isclose(check["bb_per_100"], summary["result"]["bb_per_100"], atol=1e-10, rtol=0):
        raise ValueError("Stored results do not match the paired returns")
    return records


def prior_rows(data, arm, binding):
    # Recreate the original write_json representation even when embedded in
    # the new compact file. This pins both seat scores, not only the mean.
    raw = (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()
    if hashlib.sha256(raw).hexdigest() != PRIOR_SHA256[arm]:
        raise ValueError("Unexpected original Range/DCFR results")
    original = data["binding"]
    if (original["protocol"] != PROTOCOL or original["groups"] != GROUPS
            or extension_binding(original) != binding
            or data["report"]["calibrated"] is not (arm == "specialist")):
        raise ValueError("Historical match settings or calibration differ")
    return _compact_rows(data, arm, range(GROUPS))


def compact(arm, rows, binding, *, prior=None):
    """Small analysis file. Retain both scores for every deal, excluding models and logs."""
    extended = binding["protocol"] == EXTENSION_PROTOCOL
    if extended != (prior is not None):
        raise ValueError("Only an extension requires original scores")
    ids = deal_ids(extended)
    report = arm_report(arm, rows, ids=ids)
    data = dict(binding=binding, report=report,
                deals=[[r["group_id"], *r["legs"]] for r in sorted(rows, key=lambda r:r["group_id"])])
    if extended:
        history = prior_rows(prior, arm, binding)
        if report["calibrated"] is not prior["report"]["calibrated"]:
            raise ValueError("Calibration changed between samples")
        all_ids = range(GROUPS+EXTRA_GROUPS)
        scores = _scores(history+rows, arm, all_ids)
        report["pooled"] = dict(hands=2*len(all_ids), result=dict(
            estimate(scores), confirmatory=False, conclusion="descriptive"))
        data["prior"] = prior
    return data


def compare_files(general, specialist, control=None):
    """Combine two independent job outputs without assuming their completion order."""
    if general["binding"] != specialist["binding"]:
        raise ValueError("Agents must share one preparation, solver, opponent and deal stream")
    binding = general["binding"]
    extended = binding["protocol"] == EXTENSION_PROTOCOL
    ids = deal_ids(extended)
    if (binding["protocol"] not in (PROTOCOL, EXTENSION_PROTOCOL) or binding["threads"] != MATCH_THREADS
            or binding["seed"] != REPLICATION_SEED or binding["groups"] != len(ids)
            or binding.get("first_group", 0) != ids.start):
        raise ValueError("Incompatible match settings")
    files = (general, specialist)
    rows = [_compact_rows(data, arm, ids) for arm, data in zip(ARMS, files)]
    result = comparison(*rows, control, ids=ids)
    if extended:
        history = [prior_rows(data["prior"], arm, binding) for arm, data in zip(ARMS, files)]
        pooled = comparison(history[0]+rows[0], history[1]+rows[1], control,
                            ids=range(GROUPS+EXTRA_GROUPS))
        for entry in pooled["results"].values():
            entry["conclusion"] = "descriptive"
        result["pooled"] = pooled
    result.update(binding=binding, search_applied_both=all(x["report"]["complete_search"]
                  for x in (general, specialist)))
    return result
