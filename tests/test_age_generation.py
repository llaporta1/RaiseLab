"""Frozen-B AGE orchestration checks with explicit public fake dynamics.

The fake context verifies sequencing, provenance, and failure handling only.
It does not assert GPU replay or implement the AGE density method; the separate
test_age_guidance.py tests exercise that real Torch implementation. All input
arrays here are programmatically generated, with no private records or fits.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prototype2_age_guidance as age
import prototype2_age_target as target
import run_prototype2_age_guidance as runner
import run_prototype2_guidance_sweep as sweep
from test_guidance_sweep import (FakeBackend, CATEGORIES, base_array, fixture_reference,
                                 historical_offsets)


class AgeFakeBackend(FakeBackend):
    """Observable public sample fixture; no training or checkpoint facilities."""

    def __init__(self):
        super().__init__()
        self.model = self
        self.age_state = None
        self.age_contexts = []
        self.age_generation_calls = 0
        self.zero_fault = None
        self.zero_audit_changes = {}
        self.smoke_fault = None
        self.smoke_audit_changes = {}
        self.fail_age_generation_on = None

    def sample(self, seed, count, offsets=None):
        value, hooks, rng = super().sample(seed, count, offsets)
        state = self.age_state
        self.calls[-1].update({"age_context": state is not None,
                              "age_strength": state["strength"] if state else None})
        if state is None:
            return value, hooks, rng
        audit = state["audit"]
        if not state["strength"]:
            audit.update(self.zero_audit_changes)
            kind = "C" if self.calls[-1]["active"] else "B"
            if self.zero_fault and self.zero_fault[:2] == (kind, seed):
                if self.zero_fault[2] == "array":
                    value[17, 0] += np.float32(.125)
                elif self.zero_fault[2] == "rng":
                    rng += ("unexpected-zero-AGE-consumption",)
            return value, hooks, rng
        public_smoke = seed == runner.PUBLIC_SMOKE_SEED
        if public_smoke and self.smoke_fault == "exception":
            raise RuntimeError("public fixture smoke failure")
        if not public_smoke:
            self.age_generation_calls += 1
            if self.age_generation_calls == self.fail_age_generation_on:
                raise RuntimeError("public fixture active-AGE generation failure")
        # A deliberately simple visible AGE change. It retains all finite tails
        # and does not pretend to reproduce the actual diffusion intervention.
        value[:, 0] += np.float32(.125)
        audit.update({
            "hook_calls": 792, "prediction_count": 50688,
            "nonzero_adjustment_count": 50688, "clipped_adjustment_count": 0,
            "max_abs_adjustment_encoded": .125, "max_abs_raw_adjustment_encoded": .125,
            "min_sigma_encoded": .002, "max_sigma_encoded": 80.0,
        })
        if public_smoke:
            audit.update(self.smoke_audit_changes)
            if self.smoke_fault == "nonfinite":
                value[0, 0] = np.nan
            elif self.smoke_fault == "categorical_hooks":
                hooks = None
            elif self.smoke_fault == "frozen_model":
                self.fingerprint_value = "mutated-public-frozen-model"
            elif self.smoke_fault == "reference":
                state["reference_ages"][0] += np.float32(.25)
        return value, hooks, rng


@contextmanager
def fake_age_context(model, target_probabilities=None, reference_ages=None, strength=1.0):
    """Explicit test substitute for hook lifecycle; never used by production CLI."""
    assert isinstance(model, AgeFakeBackend) and model.age_state is None
    active = bool(strength)
    audit = {
        "method_id": age.METHOD_ID, "active": active, "strength": float(strength),
        "hook_calls": 0, "prediction_count": 0, "nonzero_adjustment_count": 0,
        "clipped_adjustment_count": 0, "max_abs_adjustment_encoded": 0.0,
        "max_abs_raw_adjustment_encoded": 0.0, "min_sigma_encoded": None,
        "max_sigma_encoded": None, "raw_logits_preserved": True,
        "hook_registered": active, "hook_removed": not active,
    }
    if active:
        assert len(target_probabilities) == 9
        assert reference_ages.shape == (4096,)
        assert reference_ages[0] < -1 and reference_ages[-1] > 1
    else:
        assert target_probabilities is None and reference_ages is None
    model.age_contexts.append({
        "strength": float(strength),
        "target_probabilities": copy.deepcopy(target_probabilities),
        "reference_ages": None if reference_ages is None else reference_ages.copy(),
        "audit": audit,
    })
    model.age_state = {"strength": float(strength), "reference_ages": reference_ages,
                       "audit": audit}
    try:
        yield audit
    finally:
        audit["hook_removed"] = True
        model.age_state = None


def public_target_result(new_releases=1):
    """Valid public probability fixture plus an explicitly synthetic receipt."""
    payload = target.target_config()
    vector = np.arange(1, 10, dtype=np.float64)
    payload["probabilities"] = {"AGE": (vector / vector.sum()).tolist()}
    receipt = {"status": "complete", "release_count": 1,
               "target_sha256": hashlib.sha256(target._json_bytes(payload)).hexdigest(),
               "config": target.target_config(), "public_fixture": True}
    return payload, receipt, new_releases


def make_case(tmp_path, out_name="generation"):
    backend = AgeFakeBackend()
    targets = [np.arange(1, int(k) + 1, dtype=np.float64) for k in CATEGORIES]
    targets = [value / value.sum() for value in targets]
    reference = fixture_reference(base_array(sweep.REFERENCE_SEED, sweep.REFERENCE_ROWS))
    full = historical_offsets(targets, reference)
    historical = {}
    for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1):
        historical["B_private", draw] = backend.render(seed, sweep.SAMPLE_ROWS)
        historical["C", draw] = backend.render(seed, sweep.SAMPLE_ROWS, full)
    out = tmp_path / out_name
    out.mkdir()
    return SimpleNamespace(backend=backend, historical=historical, targets=targets,
                           reference=reference, offsets=full, out=out)


@pytest.fixture
def age_case(tmp_path):
    return make_case(tmp_path)


def run_case(case, ensure_target=None):
    if ensure_target is None:
        ensure_target = Mock(return_value=public_target_result())
    return runner.run_sampling(case.backend, case.historical, case.targets, case.out,
                               ensure_target=ensure_target, age_context=fake_age_context)


def make_main_case(tmp_path, monkeypatch):
    """Shared actual-entry-point fixture for downstream comparison/checker tests."""
    case = make_case(tmp_path)
    case.out.rmdir()  # The production entry point must create a new output itself.
    case.project = tmp_path / "public_original_project"
    case.run = tmp_path / "public_original_run"
    case.project.mkdir()
    case.run.mkdir()
    case.data = case.project / "public_data.npz"
    case.schema = case.project / "public_schema.json"
    case.cache = tmp_path / "public_age_cache"
    train = base_array(0, 2048)
    train[:, 0] = ((np.arange(2048) % 101 - 50) / 50).astype(np.float32)
    holdout = base_array(7, 512)
    holdout[:, 0] = ((np.arange(512) % 101 - 50) / 50).astype(np.float32)
    with case.data.open("xb") as handle:
        np.savez_compressed(handle, X_train=train, X_test=holdout, categories=CATEGORIES)
    domains = {name: list(range(int(k))) for name, k in zip(sweep.FEATURES[1:], CATEGORIES)}
    domains["RACE"] = list(range(1, 10))
    domains["HISPAN"] = [0, 1, 2, 3, 4, 9]
    case.schema.write_text(json.dumps({"features": list(sweep.FEATURES),
        "age_transform": "(AGE-50)/50", "category_domains": domains,
        "data_origin": "generated_public_fixture_no_private_records"}))
    case.context = {
        "public_fixture": True, "project_root": str(case.project.resolve()),
        "run_dir": str(case.run.resolve()), "data_npz": str(case.data.resolve()),
        "schema": str(case.schema.resolve()), "input_file_sha256": {
            str(case.data.resolve()): sweep.file_hash(case.data),
            str(case.schema.resolve()): sweep.file_hash(case.schema)}}
    case.backend.cached_targets = case.targets
    case.backend.provenance = {"public_fixture": True, "training_performed": False}
    case.backend.load_historical_samples = lambda: case.historical
    case.backend.verify_unchanged = Mock(return_value={"public_fixture_unchanged": True})
    monkeypatch.setattr(runner, "verify_context", lambda *args: case.context)

    def make_backend(context, acknowledge_trusted_checkpoint, *, allow_oracle):
        assert context == case.context and acknowledge_trusted_checkpoint and not allow_oracle
        return case.backend

    monkeypatch.setattr(runner, "HistoricalGPUBackend", make_backend)
    original_sampling = runner.run_sampling

    def explicit_fake_context(*args, **kwargs):
        return original_sampling(*args, **kwargs, age_context=fake_age_context)

    monkeypatch.setattr(runner, "run_sampling", explicit_fake_context)
    mechanism = target._create_target_from_counts
    fake_rng = Mock()
    fake_rng.laplace.return_value = np.zeros(9)
    monkeypatch.setattr(target, "_create_target_from_counts", lambda counts: mechanism(counts, rng=fake_rng))
    original_ensure = target.ensure_age_target
    case.target_calls, case.supplier_calls = [], []

    def observed_ensure(cache, supplier, input_identity, source_identity):
        case.target_calls.append({"sample_calls": len(case.backend.calls),
                                  "cache": Path(cache)})

        def observed_supplier():
            case.supplier_calls.append(True)
            return supplier()

        return original_ensure(cache, observed_supplier, input_identity, source_identity)

    monkeypatch.setattr(target, "ensure_age_target", observed_ensure)
    case.args = ["--project-root", str(case.project), "--run-dir", str(case.run),
                 "--data-npz", str(case.data), "--schema", str(case.schema),
                 "--age-target-cache", str(case.cache), "--out", str(case.out),
                 "--acknowledge-trusted-checkpoint"]
    return case


@pytest.fixture
def main_case(tmp_path, monkeypatch):
    return make_main_case(tmp_path, monkeypatch)


def test_fixed_four_arm_plan_is_separate_from_grouping_and_defines_two_paired_age_effects():
    conditions = runner.build_conditions()
    assert [item["id"] for item in conditions] == [
        "zero", "cached_all_s100", "age_only_s100", "cached_all_s100_age_s100"]
    assert [(item["categorical_strength"], item["age_strength"]) for item in conditions] == [
        (0, 0), (1, 0), (0, 1), (1, 1)]
    assert [item["active_features"] for item in conditions] == [
        [], list(sweep.FEATURES[1:]), ["AGE"], list(sweep.FEATURES)]
    assert all(item["guidance_resolution"] == "fine" and not item["grouped_features"] for item in conditions)
    plan = runner.make_plan({})
    assert plan["conditions"] == conditions
    assert plan["fixed_before_sampling"] and plan["new_training_fits"] == 0
    assert plan["maximum_new_marginal_releases"] == 1
    assert plan["age_method"]["target_edges_years"] == plan["age_target_config"]["target_edges_years"]
    assert plan["paired_contrasts"] == [
        {"baseline": "zero", "candidate": "age_only_s100"},
        {"baseline": "cached_all_s100", "candidate": "cached_all_s100_age_s100"}]


def test_full_run_gates_before_one_target_callback_and_retains_twelve_matched_outputs(age_case):
    case = age_case
    payload, receipt, _ = public_target_result()

    def ensure():
        gates = json.loads((case.out / "age_gates.json").read_text())
        assert gates["stage_order"] == runner.STAGE_ORDER[:3]
        assert gates["historical_replay_passed"] and gates["public_age_smoke"]["passed"]
        assert len(case.backend.calls) == 17
        assert len(case.backend.saved) == 6
        return payload, receipt, 1

    ensure = Mock(side_effect=ensure)
    report = run_case(case, ensure)
    ensure.assert_called_once_with()
    assert report["condition_count"] == 4 and report["sample_count"] == 12
    assert report["new_training_fits"] == 0 and report["training_performed"] is False
    assert report["new_marginal_releases"] == 1
    assert report["additional_age_epsilon"] == 1 / 6
    assert report["model_unchanged"] and report["replay"]["status"] == "passed"
    assert report["age_gates"]["status"] == "passed"
    assert report["age_gates"]["stage_order"] == runner.STAGE_ORDER
    assert len(case.backend.calls) == 23 and len(case.backend.saved) == 12
    assert len(case.backend.before_first_save) == 10
    assert sum(record["reused_successful_replay"] for record in report["samples"]) == 6
    assert len(list(case.out.rglob("*.npz"))) == 12
    assert not list(case.out.rglob("target.json"))
    for condition in report["conditions"]:
        records = [row for row in report["samples"] if row["condition_id"] == condition["id"]]
        assert [row["draw_id"] for row in records] == [1, 2, 3]
        assert [row["generation_seed"] for row in records] == list(sweep.GENERATION_SEEDS)
        assert all(row["n_rows"] == 512 for row in records)
        assert all(sweep.file_hash(row["path"]) == row["sha256"] for row in records)
    manifest = json.loads((case.out / "sample_manifest.json").read_text())
    assert manifest["samples"] == report["samples"]
    assert manifest["scope"] == report["scope"]


def test_six_zero_age_gates_match_arrays_rng_and_smoke_composes_with_original_c(age_case):
    case = age_case
    report = run_case(case)
    entries = report["age_gates"]["zero_age_replays"]
    assert len(entries) == 3
    for draw, entry in enumerate(entries, 1):
        assert entry["draw_id"] == draw
        assert entry["generation_seed"] == sweep.GENERATION_SEEDS[draw - 1]
        assert all(entry[key] for key in ("b_array_matches", "b_rng_matches", "c_array_matches", "c_rng_matches"))
    zero_context_calls = [call for call in case.backend.calls if call["age_strength"] == 0]
    assert len(zero_context_calls) == 6
    assert [call["active"] for call in zero_context_calls] == [False, True] * 3
    smoke, = [call for call in case.backend.calls if call["seed"] == runner.PUBLIC_SMOKE_SEED]
    assert smoke["count"] == 512 and smoke["age_strength"] == 1
    assert smoke["active"] and sweep.vector_hash(smoke["offsets"]) == sweep.vector_hash(case.offsets)
    info = report["age_gates"]["public_age_smoke"]
    assert info["generation_seed"] == 14026 and info["sample_rows"] == 512
    assert info["categorical_condition"] == "cached_all_s100" and info["categorical_strength"] == 1
    assert info["completed_before_target"] and not info["included_in_experiment"]
    assert info["audit"]["hook_calls"] == 792 and info["audit"]["prediction_count"] == 50688
    assert case.backend.age_contexts[6]["target_probabilities"] == age.public_fixture_probabilities()
    assert all(record["generation_seed"] != 14026 for record in report["samples"])


def test_same_categorical_offset_bytes_shared_by_matched_age_arms_and_no_age_clamping(age_case):
    case = age_case
    report = run_case(case)
    conditions = {item["id"]: item for item in report["conditions"]}
    assert conditions["zero"]["categorical_offsets_sha256"] == conditions["age_only_s100"]["categorical_offsets_sha256"]
    assert conditions["cached_all_s100"]["categorical_offsets_sha256"] == conditions["cached_all_s100_age_s100"]["categorical_offsets_sha256"]
    for record in report["samples"]:
        with np.load(record["path"], allow_pickle=False) as saved:
            array = saved["X_synthetic"]
        assert array.shape == (512, 7) and array[0, 0] < -1 and array[-1, 0] > 1
        # Every arm is evaluated against the same AGE target, even when that
        # target was not used for its generation; empirical tails remain cells.
        assert record["age_target_evaluation_sha256"] == report["age_target_sha256"]
        years = 50 + 50 * array[:, 0].astype(np.float64)
        counts = np.histogram(years, bins=[-np.inf, *age.AGE_TARGET_EDGES, np.inf])[0]
        expected_target = np.r_[0, np.arange(1, 10, dtype=float) / 45, 0]
        assert record["age_target_l1"] == pytest.approx(
            np.abs(counts / len(array) - expected_target).sum(), abs=1e-15)
        if record["age_strength"] == 0:
            old_arm = "C" if record["categorical_strength"] else "B_private"
            assert sweep._exact(array, case.historical[old_arm, record["draw_id"]])
            assert record["age_target_sha256"] is None
            assert not record["age_guidance_audit"]["hook_registered"]
        else:
            assert record["age_target_sha256"] == report["age_target_sha256"]
            expected = base_array(record["generation_seed"], 512)[:, 0] + np.float32(.125)
            np.testing.assert_array_equal(array[:, 0], expected)
    for context in case.backend.age_contexts[6:]:
        assert sweep.array_hash(context["reference_ages"]) == report["age_reference_array_sha256"]
    full_hash = sweep.vector_hash(case.offsets)
    for call in case.backend.calls:
        if call["active"]:
            assert sweep.vector_hash(call["offsets"]) == full_hash


@pytest.mark.parametrize("arm,draw", [("B_private", 1), ("C", 2), ("C", 3)])
def test_historical_replay_failure_never_calls_age_target(age_case, arm, draw):
    case = age_case
    case.historical[arm, draw][17, 0] += np.float32(.125)
    ensure = Mock(side_effect=AssertionError("Failed historical gate reached target"))
    with pytest.raises(sweep.ReplayMismatch):
        run_case(case, ensure)
    ensure.assert_not_called()
    assert case.backend.age_contexts == []
    assert case.backend.saved == []
    assert json.loads((case.out / "baseline/replay.json").read_text())["status"] == "failed"
    assert not (case.out / "sample_manifest.json").exists()


@pytest.mark.parametrize("kind,seed,defect", [
    (kind, seed, defect) for kind in ("B", "C") for seed in sweep.GENERATION_SEEDS
    for defect in ("array", "rng")])
def test_each_zero_age_array_or_rng_failure_stops_before_target(age_case, kind, seed, defect):
    case = age_case
    case.backend.zero_fault = (kind, seed, defect)
    ensure = Mock(side_effect=AssertionError("Failed zero AGE gate reached target"))
    with pytest.raises(ValueError, match="Zero-AGE replay changed"):
        run_case(case, ensure)
    ensure.assert_not_called()
    assert len(case.backend.saved) == 6
    assert not any(call["seed"] == 14026 for call in case.backend.calls)
    assert not (case.out / "sample_manifest.json").exists()
    assert case.backend.age_state is None


@pytest.mark.parametrize("fault", ["exception", "nonfinite", "categorical_hooks", "frozen_model", "reference"])
def test_active_public_smoke_failure_never_measures_age(age_case, fault):
    case = age_case
    case.backend.smoke_fault = fault
    ensure = Mock(side_effect=AssertionError("Failed public smoke reached target"))
    with pytest.raises((ValueError, RuntimeError)):
        run_case(case, ensure)
    ensure.assert_not_called()
    assert len(case.backend.saved) == 6
    assert len(case.backend.calls) == 17
    assert not (case.out / "age_target_receipt.json").exists()
    assert not (case.out / "sample_manifest.json").exists()
    assert case.backend.age_state is None


@pytest.mark.parametrize("changes", [
    {"hook_calls": 791}, {"prediction_count": 50687}, {"nonzero_adjustment_count": 0},
    {"method_id": "wrong-method"}, {"nonzero_adjustment_count": 50689},
    {"clipped_adjustment_count": 50689}, {"clipped_adjustment_count": -1},
    {"hook_calls": 792.0}, {"prediction_count": True},
    {"max_abs_adjustment_encoded": .200001}, {"max_abs_adjustment_encoded": float("nan")},
    {"max_abs_raw_adjustment_encoded": .1}, {"max_abs_raw_adjustment_encoded": float("inf")},
    {"min_sigma_encoded": 0}, {"min_sigma_encoded": 100}, {"max_sigma_encoded": float("nan")},
    {"raw_logits_preserved": False}, {"hook_registered": False},
])
def test_incomplete_or_invalid_public_smoke_audit_blocks_target(age_case, changes):
    age_case.backend.smoke_audit_changes = changes
    ensure = Mock()
    with pytest.raises(ValueError, match="AGE guidance"):
        run_case(age_case, ensure)
    ensure.assert_not_called()
    assert not (age_case.out / "age_target_receipt.json").exists()


@pytest.mark.parametrize("changes", [
    {"method_id": "wrong-method"}, {"prediction_count": 1}, {"clipped_adjustment_count": 1},
    {"max_abs_raw_adjustment_encoded": .01}, {"max_abs_adjustment_encoded": .01},
    {"min_sigma_encoded": .01}, {"max_sigma_encoded": .01},
])
def test_zero_age_audit_requires_an_exact_unregistered_bypass(age_case, changes):
    age_case.backend.zero_audit_changes = changes
    ensure = Mock()
    with pytest.raises(ValueError):
        run_case(age_case, ensure)
    ensure.assert_not_called()
    assert not any(call["seed"] == 14026 for call in age_case.backend.calls)
    assert not (age_case.out / "age_target_receipt.json").exists()


def test_reused_target_records_zero_new_releases_but_one_original_age_release(age_case):
    ensure = Mock(return_value=public_target_result(new_releases=0))
    report = run_case(age_case, ensure)
    ensure.assert_called_once()
    assert report["new_marginal_releases"] == report["scope"]["new_marginal_releases"] == 0
    assert report["cached_age_target_releases_reused"] == 1
    assert report["age_gates"]["age_target"]["status"] == "reused"
    assert report["age_gates"]["age_target"]["new_release_count"] == 0
    assert report["additional_age_epsilon"] == 1 / 6


def test_generation_failure_preserves_controls_and_successful_draws_without_retry(age_case):
    case = age_case
    case.backend.fail_age_generation_on = 2
    ensure = Mock(return_value=public_target_result())
    with pytest.raises(RuntimeError, match="active-AGE generation failure"):
        run_case(case, ensure)
    ensure.assert_called_once()
    assert case.backend.age_generation_calls == 2
    assert len(case.backend.saved) == len(list(case.out.rglob("*.npz"))) == 7
    assert (case.out / "age_target_receipt.json").exists()
    assert not (case.out / "sample_manifest.json").exists()
    assert not (case.out / "COMPLETED.json").exists()
    assert case.backend.age_state is None


def test_main_creates_twelve_outputs_ten_hashed_artifacts_and_one_reusable_target(main_case):
    case = main_case
    assert runner.main(case.args) == 0
    completed = json.loads((case.out / "COMPLETED.json").read_text())
    results = json.loads((case.out / "results.json").read_text())
    plan = json.loads((case.out / "plan.json").read_text())
    assert completed["condition_count"] == 4 and completed["sample_count"] == 12
    assert completed["new_training_fits"] == 0 and completed["new_marginal_releases"] == 1
    assert completed["cached_age_target_releases_reused"] == 1
    assert len(completed["artifact_sha256"]) == 10
    assert set(completed["artifact_sha256"]) == set(runner.ARTIFACT_NAMES)
    assert len(plan["runner_source_sha256"]) == 5
    assert plan["conditions"] == runner.build_conditions()
    assert results["runtime"]["public_fixture"] and results["inputs_unchanged"]
    assert results["age_target_sha256"] == completed["age_target_sha256"]
    for name, digest in completed["artifact_sha256"].items():
        assert sweep.file_hash(case.out / name) == digest
    assert len(case.target_calls) == len(case.supplier_calls) == 1
    assert case.target_calls[0]["sample_calls"] == 17
    assert len(list(case.out.rglob("*.npz"))) == 12
    assert not (case.out / "FAILED.json").exists()
    assert not list(case.out.rglob("target.json"))
    inputs = {"data_npz_sha256": sweep.file_hash(case.data), "schema_sha256": sweep.file_hash(case.schema)}
    cache = target.inspect_cache(case.cache, inputs, target.current_source_identity())
    assert cache["status"] == "complete"
    assert cache["receipt"] == json.loads((case.out / "age_target_receipt.json").read_text())


def test_main_new_output_reuses_cache_without_second_supplier_call(main_case, tmp_path):
    case = main_case
    assert runner.main(case.args) == 0
    before = {path.name: path.read_bytes() for path in case.cache.iterdir()}
    new_out = tmp_path / "generation_reusing_target"
    args = list(case.args)
    args[args.index("--out") + 1] = str(new_out)
    assert runner.main(args) == 0
    completed = json.loads((new_out / "COMPLETED.json").read_text())
    assert completed["new_marginal_releases"] == 0
    assert len(case.target_calls) == 2 and len(case.supplier_calls) == 1
    assert {path.name: path.read_bytes() for path in case.cache.iterdir()} == before


def test_main_failure_writes_receipt_and_preserves_target_and_existing_samples(main_case):
    case = main_case
    case.backend.fail_age_generation_on = 2
    assert runner.main(case.args) == 2
    failed = json.loads((case.out / "FAILED.json").read_text())
    assert failed["no_automatic_retry"] and failed["partial_outputs_retained"]
    assert failed["age_target_cache_must_be_preserved"]
    assert failed["error_type"] == "RuntimeError"
    assert (case.cache / "COMPLETED.json").exists()
    assert (case.out / "age_target_receipt.json").exists()
    assert len(list(case.out.rglob("*.npz"))) == 7
    assert not (case.out / "COMPLETED.json").exists()
    before = {path.relative_to(case.out): path.read_bytes() for path in case.out.rglob("*") if path.is_file()}
    assert runner.main(case.args) == 2  # Existing output cannot be overwritten or retried.
    assert {path.relative_to(case.out): path.read_bytes() for path in case.out.rglob("*") if path.is_file()} == before
    assert len(case.target_calls) == len(case.supplier_calls) == 1


def test_check_files_does_not_import_numerics_load_checkpoint_create_cache_or_measure(tmp_path):
    code = r'''
import builtins, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy', 'torch', 'pandas', 'scipy'}:
        raise AssertionError('Numerical package imported by --check-files')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import run_prototype2_age_guidance as runner
root = Path(sys.argv[2]).resolve()
data, schema = root/'original'/'data.npz', root/'original'/'schema.json'
context = {'project_root': str(root/'original'), 'run_dir': str(root/'historical'),
           'data_npz': str(data), 'schema': str(schema),
           'input_file_sha256': {str(data): 'a'*64, str(schema): 'b'*64}}
runner.verify_context = lambda *args: context
def forbidden(*args, **kwargs):
    raise AssertionError('Preflight reached a checkpoint or AGE measurement')
runner.HistoricalGPUBackend = forbidden
runner.target.ensure_age_target = forbidden
status = runner.main(['--project-root', context['project_root'], '--run-dir', context['run_dir'],
                      '--data-npz', str(data), '--schema', str(schema),
                      '--age-target-cache', str(root/'cache'), '--check-files'])
assert not any(name in sys.modules for name in ['numpy','torch','pandas','scipy'])
assert not (root/'cache').exists()
raise SystemExit(status)
'''
    result = subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPTS), str(tmp_path)],
                            check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FILES VERIFIED" in result.stdout and "cache is absent" in result.stdout
    assert list(tmp_path.iterdir()) == []
