"""Immutable inference-only Wide P200--P320 round-robin sources.

Preparation imports only the standard library. Runtime verification checks all
24 input files, production provenance and continuation ancestry before loading
any pickle. The pins refer to published policies, never full recovery states.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from .checkpoint_round_robin_contract import LABELS

SOURCES = Path(__file__).parent / "data" / "checkpoint_round_robin_sources.json"
_FILES = ("policy.pkl", "marker.json", "continuation.json")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_SOURCE_PREFIX = "gs://clever-overview-399515-fhp-escher-results/hulhe/"
_RUNS = {176: "hulhe-wide-p176-plus72-20261201-235114",
         248: "hulhe-wide-p248-plus72-20261205-194115"}
_LAYOUT = {"name": "strategic_player_v5", "total_size": 417,
           "card_size": 208, "strategic_size": 95}
_MODEL = {"type": "structured_hulhe_mlp_v2", "layout": _LAYOUT,
          "hidden_layers": [512, 512, 512], "branch_width": 128, "output_size": 3}


def load_sources():
    """Return the checked-in generation-pinned, checksum-pinned source contract."""
    value = json.loads(SOURCES.read_text())
    if (value.get("schema_version") != 1 or value.get("labels") != list(LABELS)
            or set(value.get("policies", {})) != set(LABELS)
            or value.get("training_seed") != 20261115
            or value.get("policy_group_sampling") != "objective_mass"
            or value.get("training_source_fingerprint") !=
                "50599477cb1b754a3bb64deaab2dbd816684f066c1e5cf4f60fad19aabad7c92"):
        raise ValueError("Invalid round-robin source contract")
    architecture = value.get("architecture", {})
    encoder = architecture.get("feature_encoder", {})
    game = architecture.get("game", {})
    config = value.get("training_config", {})
    if (set(architecture) != {"game", "feature_encoder", "input_size", "num_actions",
                              "policy_network_layers", "policy_model"}
            or architecture["input_size"] != 417 or architecture["num_actions"] != 3
            or architecture["policy_network_layers"] != [512, 512, 512]
            or architecture["policy_model"] != _MODEL
            or encoder.get("id") != "hulhe_strategic_limit_v5" or encoder.get("version") != 5
            or encoder.get("policy_layout") != _LAYOUT
            or encoder.get("game_contract_id") != "hulhe_fell_omen2_limit_v1"
            or game.get("contract_id") != "hulhe_fell_omen2_limit_v1"
            or game.get("name") != "HULHE"
            or game.get("parameters", {}).get("betting") != "limit"
            or config.get("game_name") != "HULHE"
            or config.get("feature_encoder_id") != encoder["id"]
            or config.get("average_policy_network_layers") != [512, 512, 512]
            or config.get("structured_branch_width") != 128
            or config.get("policy_group_sampling") != "objective_mass"):
        raise ValueError("The round robin requires the original common Wide policy architecture")
    manifests = {}
    for label in LABELS:
        row = value["policies"][label]
        baseline = 176 if int(label[1:]) <= 248 else 248
        if (row.get("label") != label or row.get("hours") != int(label[1:])
                or type(row.get("iteration")) is not int or row["iteration"] <= 0
                or row.get("seed") != value["training_seed"]
                or not isinstance(row.get("active_seconds"), (int, float))
                or not math.isfinite(row["active_seconds"])
                or row["active_seconds"] < row["hours"] * 3600
                or set(row.get("objects", {})) != set(_FILES)
                or row.get("source_run") != _RUNS[baseline]
                or row.get("source_uri") != _SOURCE_PREFIX + _RUNS[baseline]
                or row.get("source_baseline_hours") != baseline
                or row.get("source_final_label") != f"P{baseline + 72}"):
            raise ValueError("Invalid source identity for " + label)
        for filename, pin in row["objects"].items():
            remote_name = {"policy.pkl": label + ".pkl", "marker.json": label + ".json",
                           "continuation.json": "continuation.json"}[filename]
            if (set(pin) != {"uri", "generation", "size", "sha256"}
                    or pin["uri"] != row["source_uri"] + "/" + remote_name
                    or not isinstance(pin["generation"], str)
                    or not re.fullmatch(r"[1-9][0-9]*", pin["generation"])
                    or type(pin["size"]) is not int or pin["size"] <= 0
                    or not _HEX.fullmatch(str(pin["sha256"]))):
                raise ValueError("Invalid immutable source object for " + label + "/" + filename)
        manifest = row["objects"]["continuation.json"]
        if manifests.setdefault(row["source_run"], manifest) != manifest:
            raise ValueError("Policies from the same run require the same immutable continuation")
    return value


def file_pins(sources=None):
    """Map staged paths (e.g. P200/policy.pkl) to immutable source objects."""
    value = load_sources() if sources is None else sources
    return {label + "/" + name: deepcopy(value["policies"][label]["objects"][name])
            for label in LABELS for name in _FILES}


def _checked_file(root, relative, pin):
    path = root / relative
    if root.is_symlink():
        raise ValueError("Source input paths must not be symlinks")
    component = root
    for part in Path(relative).parts:
        component /= part
        if component.is_symlink():
            raise ValueError("Source input paths must not be symlinks: " + relative)
    if not path.is_file() or path.stat().st_size != pin["size"]:
        raise ValueError("Source input missing or wrong size: " + relative)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != pin["sha256"]:
        raise ValueError("Source input checksum mismatch: " + relative)
    return path


def _validate_metadata(label, row, training, marker, sources):
    baseline = row["source_baseline_hours"]
    if (training.get("status") != "TRAINING_COMPLETE" or training.get("smoke") is not False
            or training.get("final_recovery_verified") is not True
            or training.get("training_source_fingerprint") != sources["training_source_fingerprint"]
            or training.get("baseline_hours") != baseline
            or training.get("stage_seconds") != 21600
            or training.get("additional_active_seconds") != 259200
            or training.get("stage_count") != 12
            or training.get("labels") != [f"P{h}" for h in range(baseline, baseline + 73, 6)]
            or training.get("current_stage") != row["source_final_label"]):
        raise ValueError(label + " requires a completed, verified production training source")
    saved = training.get("checkpoints", {}).get(label)
    if not isinstance(saved, dict) or marker != saved:
        raise ValueError(label + " marker differs from its completed training manifest")
    if (marker.get("label") != label or marker.get("sha256") != row["objects"]["policy.pkl"]["sha256"]
            or marker.get("outer_iteration") != row["iteration"]
            or marker.get("active_seconds") != row["active_seconds"]
            or marker.get("recovery") != f"state_{row['iteration']:06d}"
            or marker.get("smoke") is not False or marker.get("experimental_smoke", False) is not False):
        raise ValueError(label + " published production policy identity differs from its source pin")
    metrics = marker.get("metrics", {})
    validation = metrics.get("policy_validation", {})
    if (metrics.get("iteration") != row["iteration"]
            or metrics.get("training_elapsed_seconds") != row["active_seconds"]
            or metrics.get("policy_fitted") is not True or metrics.get("recovery_saved") is not True
            or validation.get("group_sampling") != "objective_mass"
            or validation.get("policy_sampling_seed") != [row["seed"], row["iteration"]]):
        raise ValueError(label + " does not attest to corrected objective_mass policy grouping")
    stage = training.get("stages", {}).get(label, {})
    if stage.get("returncode") != 0 or stage.get("timed_out") is not False:
        raise ValueError(label + " training stage did not complete successfully")


def _load_payload(path):
    # Pickle is executable: this import and load must follow ALL input checks.
    from .checkpointing import load_checkpoint_payload
    return load_checkpoint_payload(path)


def _validate_payload(payload, row, architecture, training_config):
    if (payload.get("type") != "hulhe_ucv_escher_policy_checkpoint" or payload.get("version") != 2
            or payload.get("framework") != "pytorch" or payload.get("algorithm") != "UCV-ESCHER"
            or payload.get("seed") != row["seed"]
            or payload.get("outer_iteration") != row["iteration"]
            or payload.get("training_elapsed_seconds") != row["active_seconds"]):
        raise ValueError(row["label"] + " payload identity differs from its publication")
    for key, expected in architecture.items():
        if payload.get(key) != expected:
            raise ValueError(row["label"] + " payload " + key + " differs from the common architecture")
    if payload.get("training_config") != training_config:
        raise ValueError(row["label"] + " payload training configuration differs from the original Wide recipe")
    if not isinstance(payload.get("policy_state_dict"), dict) or not payload["policy_state_dict"]:
        raise ValueError(row["label"] + " contains no average-policy weights")


def verify_inputs(inputs):
    """Verify every input, then reload policy identity; safe to repeat after play.

    Return inference-only evaluator specifications and the immutable source
    contract augmented by verification evidence. Never write source files.
    """
    root = Path(inputs).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Source input directory is missing or a symbolic link")
    sources = load_sources()
    paths = {relative: _checked_file(root, relative, pin)
             for relative, pin in file_pins(sources).items()}
    # All policy, marker and continuation hashes precede the first pickle load.
    markers, continuations = {}, {}
    for label in LABELS:
        markers[label] = json.loads(paths[label + "/marker.json"].read_text())
        continuations[label] = json.loads(paths[label + "/continuation.json"].read_text())
        _validate_metadata(label, sources["policies"][label], continuations[label], markers[label], sources)
    for label in LABELS:
        if (sources["policies"][label]["source_baseline_hours"] == 248
                and continuations[label].get("checkpoints", {}).get("P248") != markers["P248"]):
            raise ValueError(label + " continuation ancestry differs from the pinned P248 policy")
    specs = {}
    for label in LABELS:
        checkpoint = paths[label + "/policy.pkl"]
        _validate_payload(_load_payload(checkpoint), sources["policies"][label],
                          sources["architecture"], sources["training_config"])
        specs[label] = {"kind": "checkpoint", "checkpoint": str(checkpoint.resolve())}
    sources["verification"] = {"status": "VERIFIED", "policy_count": len(LABELS),
        "input_file_count": len(paths), "all_checksums_verified_before_any_deserialization": True,
        "production_metadata_verified": True, "continuation_ancestry_verified": True,
        "common_architecture_verified": True, "common_training_config_verified": True,
        "policy_group_sampling": "objective_mass", "inference_only": True}
    return specs, sources
