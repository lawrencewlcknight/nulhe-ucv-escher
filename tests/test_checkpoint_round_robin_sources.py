"""Immutable provenance and pre-deserialization gates for the Wide tournament."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hulhe_escher import checkpoint_round_robin_sources as sources
from hulhe_escher.checkpoint_round_robin_contract import LABELS


def test_pins_cover_original_wide_policies_and_only_inference_metadata():
    contract = sources.load_sources()
    pins = sources.file_pins()
    assert tuple(contract["policies"]) == LABELS
    assert len(pins) == 24
    assert len({pin["uri"] for pin in pins.values()}) == 18
    assert contract["policies"]["P200"]["iteration"] == 5782
    assert contract["policies"]["P320"]["iteration"] == 9128
    assert pins["P200/policy.pkl"] == {
        "uri": "gs://clever-overview-399515-fhp-escher-results/hulhe/"
               "hulhe-wide-p176-plus72-20261201-235114/P200.pkl",
        "generation": "1796259871328180", "size": 3123807,
        "sha256": "d9dd50d7d4a36dc22f654415ad00d88451e2965924a573fa95246a0666f4b898"}
    assert pins["P320/policy.pkl"]["sha256"] == "6b655efa4fb5ca0c86a22c034074c93bef89cd407a240fe0e6a38f0176cad207"
    assert all(pin["generation"].isdigit() for pin in pins.values())
    assert not any("training/" in pin["uri"] or pin["uri"].endswith(".gz") for pin in pins.values())
    assert sources.file_pins()["P320/policy.pkl"] is not pins["P320/policy.pkl"]
    architecture = contract["architecture"]
    assert architecture["feature_encoder"]["id"] == "hulhe_strategic_limit_v5"
    assert architecture["feature_encoder"]["policy_layout"]["strategic_size"] == 95
    assert architecture["input_size"] == 417
    assert architecture["num_actions"] == 3
    assert architecture["policy_network_layers"] == [512, 512, 512]
    assert architecture["policy_model"]["branch_width"] == 128


def test_preparation_imports_without_scientific_runtime():
    code = ("import sys; from hulhe_escher.checkpoint_round_robin_sources import load_sources, file_pins; "
            "assert len(file_pins()) == 24; "
            "assert not {'torch','numpy','pyspiel'} & set(sys.modules)")
    subprocess.run([sys.executable, "-S", "-c", code], check=True,
                   cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)


@pytest.fixture
def verified_fixture(tmp_path, monkeypatch):
    contract = sources.load_sources()
    payloads, metadata, markers, policies = {}, {}, {}, {}
    for label in LABELS:
        row = contract["policies"][label]
        policies[label] = ("test checkpoint " + label).encode()
        markers[label] = dict(label=label, sha256=hashlib.sha256(policies[label]).hexdigest(),
            outer_iteration=row["iteration"], active_seconds=row["active_seconds"], smoke=False,
            recovery=f"state_{row['iteration']:06d}", metrics=dict(iteration=row["iteration"],
                training_elapsed_seconds=row["active_seconds"], policy_fitted=True, recovery_saved=True,
                policy_validation=dict(group_sampling="objective_mass",
                    policy_sampling_seed=[row["seed"], row["iteration"]])))
    for label in LABELS:
        row = contract["policies"][label]
        baseline = row["source_baseline_hours"]
        labels = [f"P{h}" for h in range(baseline, baseline + 73, 6)]
        training = dict(status="TRAINING_COMPLETE", smoke=False, final_recovery_verified=True,
            training_source_fingerprint=contract["training_source_fingerprint"], labels=labels,
            baseline_hours=baseline, stage_seconds=21600, additional_active_seconds=259200,
            stage_count=12, current_stage=row["source_final_label"],
            checkpoints={name:marker for name,marker in markers.items() if name in labels},
            stages={name:dict(returncode=0,timed_out=False) for name in labels[1:]})
        metadata[label] = {"marker.json":markers[label], "continuation.json":training}
        payloads[label] = dict(deepcopy(contract["architecture"]),
            type="hulhe_ucv_escher_policy_checkpoint",version=2,framework="pytorch",algorithm="UCV-ESCHER",
            seed=row["seed"],outer_iteration=row["iteration"], training_elapsed_seconds=row["active_seconds"],
            training_config=deepcopy(contract["training_config"]), policy_state_dict={"placeholder":object()})
        for filename, content in {"policy.pkl":policies[label], **{name:json.dumps(obj).encode()
                                  for name,obj in metadata[label].items()}}.items():
            path = tmp_path / label / filename
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
            row["objects"][filename].update(size=len(content),sha256=hashlib.sha256(content).hexdigest())
    calls = []
    def load(path):
        calls.append(path)
        return payloads[path.parent.name]
    monkeypatch.setattr(sources, "load_sources", lambda: deepcopy(contract))
    monkeypatch.setattr(sources, "_load_payload", load)
    return tmp_path, contract, payloads, metadata, calls


def rewrite_metadata(fixture, label, filename):
    root, contract, _, metadata, _ = fixture
    raw = json.dumps(metadata[label][filename]).encode()
    (root / label / filename).write_bytes(raw)
    contract["policies"][label]["objects"][filename].update(
        size=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def test_verifies_sources_and_rechecks_after_play_without_writes(verified_fixture):
    root, _, _, _, calls = verified_fixture
    originals = {p:p.read_bytes() for p in root.rglob("*") if p.is_file()}
    specs, checked = sources.verify_inputs(root)
    assert list(specs) == list(LABELS)
    assert all(Path(spec["checkpoint"]).is_absolute() and spec["kind"] == "checkpoint"
               for spec in specs.values())
    assert len(calls) == 8
    assert checked["verification"]["all_checksums_verified_before_any_deserialization"]
    assert checked["verification"]["continuation_ancestry_verified"]
    assert checked["verification"]["common_training_config_verified"]
    assert sources.verify_inputs(root) == (specs, checked)
    assert all(path.read_bytes() == content for path,content in originals.items())
    path = root / "P320/policy.pkl"
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    calls.clear()
    with pytest.raises(ValueError, match="checksum"):
        sources.verify_inputs(root)
    assert not calls


@pytest.mark.parametrize("filename", ["policy.pkl", "marker.json", "continuation.json"])
@pytest.mark.parametrize("same_size", [False, True])
def test_all_file_checks_precede_first_deserialization(verified_fixture, filename, same_size):
    root, _, _, _, calls = verified_fixture
    path = root / "P320" / filename
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:] if same_size else b"broken")
    with pytest.raises(ValueError, match="checksum" if same_size else "size"):
        sources.verify_inputs(root)
    assert calls == []


@pytest.mark.parametrize("failure", ["smoke", "reload", "fingerprint", "stage", "marker",
    "grouping", "seed", "marker_smoke", "experimental_smoke", "baseline", "labels", "elapsed"])
def test_all_production_semantics_precede_deserialization(verified_fixture, failure):
    root, _, _, metadata, calls = verified_fixture
    marker = metadata["P320"]["marker.json"]
    training = metadata["P320"]["continuation.json"]
    if failure == "smoke": training["smoke"] = True
    if failure == "reload": training["final_recovery_verified"] = False
    if failure == "fingerprint": training["training_source_fingerprint"] = "0"*64
    if failure == "stage": training["stages"]["P320"]["timed_out"] = True
    if failure == "marker": training["checkpoints"]["P320"] = dict(marker, outer_iteration=0)
    if failure == "grouping": marker["metrics"]["policy_validation"]["group_sampling"] = "uniform"
    if failure == "seed": marker["metrics"]["policy_validation"]["policy_sampling_seed"] = [0,0]
    if failure == "marker_smoke": marker["smoke"] = True
    if failure == "experimental_smoke": marker["experimental_smoke"] = True
    if failure == "baseline": training["baseline_hours"] = 176
    if failure == "labels": training["labels"].remove("P254")
    if failure == "elapsed": marker["metrics"]["training_elapsed_seconds"] = 0
    rewrite_metadata(verified_fixture,"P320","marker.json")
    rewrite_metadata(verified_fixture,"P320","continuation.json")
    with pytest.raises(ValueError):
        sources.verify_inputs(root)
    assert calls == []


def test_rejects_wrong_continuation_ancestry_before_deserialization(verified_fixture):
    root, _, _, metadata, calls = verified_fixture
    training = metadata["P320"]["continuation.json"]
    training["checkpoints"]["P248"] = dict(training["checkpoints"]["P248"], sha256="0"*64)
    rewrite_metadata(verified_fixture,"P320","continuation.json")
    with pytest.raises(ValueError, match="P320 continuation ancestry"):
        sources.verify_inputs(root)
    assert calls == []


@pytest.mark.parametrize("field,value", [
    ("outer_iteration",0),("seed",0),("training_elapsed_seconds",0),("version",1),
    ("framework","other"),("game",{}),("feature_encoder",{}),
    ("policy_network_layers",[256,256,256]),("input_size",412),("num_actions",7),
    ("policy_model",{}),("policy_state_dict",{}),
])
def test_rejects_wrong_payload_identity_or_architecture(verified_fixture, field, value):
    root, _, payloads, _, _ = verified_fixture
    payloads["P248"][field] = value
    with pytest.raises(ValueError, match="P248"):
        sources.verify_inputs(root)


@pytest.mark.parametrize("field,value", [("policy_group_sampling","uniform"),
    ("structured_branch_width",96),("feature_encoder_id","hulhe_strategic_limit_v3"),
    ("average_policy_train_steps",1)])
def test_rejects_changed_training_recipe(verified_fixture, field, value):
    root, _, payloads, _, _ = verified_fixture
    payloads["P320"]["training_config"][field] = value
    with pytest.raises(ValueError, match="P320 payload training configuration"):
        sources.verify_inputs(root)


@pytest.mark.parametrize("relative", ["P200/policy.pkl", "P200"])
def test_rejects_symlink_before_loading(verified_fixture, relative):
    root, _, _, _, calls = verified_fixture
    path = root / relative
    original = path.with_name("original")
    path.rename(original)
    path.symlink_to(original, target_is_directory=original.is_dir())
    with pytest.raises(ValueError, match="symlink"):
        sources.verify_inputs(root)
    assert not calls


@pytest.mark.parametrize("failure", ["generation", "source_run", "shared_manifest", "encoder", "sampling"])
def test_rejects_changed_source_contract(tmp_path, monkeypatch, failure):
    contract = sources.load_sources()
    row = contract["policies"]["P200"]
    if failure == "generation": row["objects"]["policy.pkl"]["generation"] = ""
    if failure == "source_run": row["source_run"] = "different-wide-run"
    if failure == "shared_manifest": row["objects"]["continuation.json"]["generation"] = "123"
    if failure == "encoder": contract["architecture"]["feature_encoder"]["version"] = 3
    if failure == "sampling": contract["training_config"]["policy_group_sampling"] = "uniform"
    replacement = tmp_path / "pins.json"
    replacement.write_text(json.dumps(contract))
    monkeypatch.setattr(sources,"SOURCES",replacement)
    with pytest.raises(ValueError):
        sources.load_sources()
