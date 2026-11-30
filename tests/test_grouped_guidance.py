"""Portable public-fixture checks for grouped offsets and frozen-B orchestration.

No private records, target releases, GPU checkpoint, or actual CUDA generation
are used. The bundled grouping contains public category metadata only.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prototype2_grouped_guidance as grouped
import run_prototype2_grouped_guidance as runner
import run_prototype2_guidance_sweep as sweep
from test_guidance_sweep import (FakeBackend, case, historical_offsets,
                                 assert_failed_before_grid)

MAPPING_PATH = SCRIPTS.parent / "configs/prototype2/raise_occ8_ind16_v1.json"


@pytest.fixture
def mapping():
    assert hashlib.sha256(MAPPING_PATH.read_bytes()).hexdigest() == grouped.GROUPING_SHA256
    return json.loads(MAPPING_PATH.read_text())


@pytest.fixture
def schema_path(tmp_path, mapping):
    # Public ordered code domains, not private rows or empirical frequencies.
    schema = {"features": list(sweep.FEATURES), "category_domains": {
        name: mapping["columns"][name]["ordered_domain"] for name in ("OCC", "IND")}}
    path = tmp_path / "public_schema.json"
    path.write_text(json.dumps(schema))
    return path


def test_fixed_grid_and_pinned_map_roundtrip(schema_path, mapping):
    loaded, audit = grouped.load_grouping(MAPPING_PATH, schema_path)
    assert loaded == mapping
    assert audit["mapping_sha256"] == grouped.GROUPING_SHA256
    assert audit["actual_schema_file_checked"] and audit["exact_ordered_schema_match"]
    conditions = grouped.build_conditions()
    assert [item["id"] for item in conditions] == [
        "zero", "cached_all_s050", "cached_all_s100",
        "cached_grouped_occ_ind_all_s050", "cached_grouped_occ_ind_all_s100"]
    assert [item["guidance_resolution"] for item in conditions] == [
        "none", "fine", "fine", "grouped_occ_ind", "grouped_occ_ind"]
    assert [item["strength"] for item in conditions] == [0, .5, 1, .5, 1]
    assert all(item["active_features"] == list(sweep.FEATURES[1:]) for item in conditions[1:])
    for name, count in (("OCC", 8), ("IND", 16)):
        assert audit["columns"][name]["one_group_per_code"]
        assert audit["columns"][name]["group_count"] == count


def test_mapping_bytes_and_reordered_schema_are_rejected(tmp_path, schema_path):
    bad = tmp_path / "changed_map.json"
    bad.write_bytes(MAPPING_PATH.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        grouped.load_grouping(bad, schema_path)
    schema = json.loads(schema_path.read_text())
    schema["category_domains"]["OCC"][:2] = reversed(schema["category_domains"]["OCC"][:2])
    schema_path.write_text(json.dumps(schema))
    with pytest.raises(ValueError, match="ordered domain differs"):
        grouped.load_grouping(MAPPING_PATH, schema_path)


@pytest.mark.parametrize("defect", ["missing_record", "wrong_lookup", "wrong_group_codes", "wrong_domain"])
def test_incomplete_or_inconsistent_mapping_fails(mapping, schema_path, defect):
    column = mapping["columns"]["OCC"]
    if defect == "missing_record":
        column["records"].pop()
    elif defect == "wrong_lookup":
        column["index_to_group"][1] = 0
    elif defect == "wrong_group_codes":
        column["groups"][1]["codes"].pop()
    else:
        column["ordered_domain"][1] = -9
    with pytest.raises(ValueError):
        grouped.validate_mapping(mapping, json.loads(schema_path.read_text()))


@pytest.mark.parametrize("strength,index", [(0.5, 3), (1.0, 4)])
def test_grouped_offsets_sum_before_log_then_lift_without_mutating_inputs(case, mapping, strength, index):
    _, _, targets, reference, _ = case
    before = copy.deepcopy((targets, reference, mapping))
    condition = grouped.build_conditions()[index]
    actual = grouped.make_condition_offsets(condition, targets, reference, historical_offsets, mapping)
    fine = historical_offsets(targets, reference, strength)
    for j in range(4):
        assert actual[j].tobytes() == fine[j].tobytes()
    for j, name in ((4, "OCC"), (5, "IND")):
        lookup = np.asarray(mapping["columns"][name]["index_to_group"])
        n_groups = mapping["columns"][name]["group_count"]
        sums_t = np.array([targets[j][lookup == g].sum() for g in range(n_groups)])
        sums_r = np.array([reference[j][lookup == g].sum() for g in range(n_groups)])
        expected = strength * np.clip(np.log(np.maximum(sums_t, 1e-8)) -
                                      np.log(np.maximum(sums_r, 1e-8)), -2, 2)
        np.testing.assert_allclose(actual[j], expected[lookup], rtol=0, atol=2e-14)
        assert actual[j].shape == (sweep.CATEGORIES[j],)
        for g in range(n_groups):
            assert len(np.unique(actual[j][lookup == g])) == 1
        # Averaging individual clipped log offsets is a different operation.
        averaged_fine = np.array([fine[j][lookup == g].mean() for g in range(n_groups)])
        assert np.max(np.abs(averaged_fine - expected)) > 0.01
    for original, current in zip(before[0] + before[1], targets + reference):
        assert original.tobytes() == current.tobytes()
    assert mapping == before[2]


def test_only_within_group_redistribution_has_zero_group_offset(case, mapping):
    _, _, targets, reference, _ = case
    column = mapping["columns"]["OCC"]
    lookup = np.asarray(column["index_to_group"])
    # Equal total mass within every group but unequal fine probabilities.
    reference[4] = np.full(531, 1 / 531, dtype=np.float64)
    targets[4] = reference[4].copy()
    a, b = np.flatnonzero(lookup == 1)[:2]
    targets[4][a] *= 1.8
    targets[4][b] *= .2
    result = grouped.make_condition_offsets(grouped.build_conditions()[4], targets, reference,
                                            historical_offsets, mapping)
    np.testing.assert_allclose(result[4], 0, rtol=0, atol=2e-14)
    fine = historical_offsets(targets, reference, 1)[4]
    assert fine[a] > 0.5 and fine[b] < -1.5


def test_aggregation_does_not_add_a_second_pseudocount(case, mapping):
    _, _, _, reference, _ = case
    for j, name in ((4, "OCC"), (5, "IND")):
        lookup = np.asarray(mapping["columns"][name]["index_to_group"])
        actual = grouped.aggregate_probabilities(reference[j], mapping["columns"][name])
        expected = np.bincount(lookup, weights=reference[j], minlength=len(actual))
        np.testing.assert_array_equal(actual, expected)
        assert abs(actual.sum() - 1) < 1e-12


def test_zero_and_fine_controls_remain_exact_original_offsets(case, mapping):
    _, _, targets, reference, _ = case
    for condition in grouped.build_conditions()[:3]:
        actual = grouped.make_condition_offsets(condition, targets, reference, historical_offsets, mapping)
        expected = sweep.make_condition_offsets(condition, targets, reference, historical_offsets)
        assert all(a.tobytes() == b.tobytes() for a, b in zip(actual, expected))
    altered = grouped.build_conditions()[3]
    altered["active_features"].append("AGE")
    with pytest.raises(ValueError, match="fixed plan"):
        grouped.make_condition_offsets(altered, targets, reference, historical_offsets, mapping)


def test_grouped_generation_gates_before_saving_and_retains_matched_fine_controls(case, mapping):
    backend, historical, targets, reference, out = case
    result = sweep.run_sampling(backend, historical, targets, out, mode="grouped", grouping=mapping)
    assert result["mode"] == "grouped"
    assert result["condition_count"] == 5 and result["sample_count"] == 15
    assert len(backend.before_first_save) == 10  # reference + (B,zero,C) three times
    assert len(backend.calls) == 19  # plus nine new grid draws
    assert sum(r["reused_successful_replay"] for r in result["samples"]) == 6
    assert result["new_training_fits"] == result["new_marginal_releases"] == 0
    assert result["scope"]["age_guidance"] is False
    assert result["scope"]["oracle_target_constructed"] is False
    for condition in result["conditions"]:
        offsets = grouped.make_condition_offsets(condition, targets, reference, historical_offsets, mapping)
        records = [r for r in result["samples"] if r["condition_id"] == condition["id"]]
        assert [r["generation_seed"] for r in records] == list(sweep.GENERATION_SEEDS)
        for record in records:
            with np.load(record["path"], allow_pickle=False) as saved:
                array = saved["X_synthetic"]
            expected = backend.render(record["generation_seed"], 512, offsets)
            assert array.dtype == expected.dtype and array.tobytes() == expected.tobytes()
            assert record["guidance_resolution"] == condition["guidance_resolution"]
            assert set(record["coarse_cached_target_l1"]) == {"OCC", "IND"}
            for name in ("OCC", "IND"):
                assert 0 <= record["coarse_cached_target_l1"][name] <= record["cached_target_l1"][name] + 1e-12
    manifest = json.loads((out / "sample_manifest.json").read_text())
    assert manifest["samples"] == result["samples"]


def test_grouped_mode_retains_historical_zero_rng_failure_gate(case, mapping):
    backend, historical, targets, _, out = case
    backend.mismatch_zero_rng = True
    with pytest.raises(sweep.ReplayMismatch):
        sweep.run_sampling(backend, historical, targets, out, mode="grouped", grouping=mapping)
    assert_failed_before_grid(case)


@pytest.mark.parametrize("mode,has_mapping", [("grouped", False), ("replay", True), ("sweep", True)])
def test_mapping_cannot_silently_change_an_old_mode(case, mapping, mode, has_mapping):
    backend, historical, targets, _, out = case
    with pytest.raises(ValueError, match="grouping map"):
        sweep.run_sampling(backend, historical, targets, out, mode=mode,
                           grouping=mapping if has_mapping else None)
    assert not backend.calls


def test_check_files_has_no_numerical_import_or_checkpoint_loading(schema_path, tmp_path):
    code = '''
import sys
sys.path.insert(0, sys.argv[1])
import run_prototype2_grouped_guidance as runner
runner.verify_context = lambda *args: {"public_fixture_verification": True}
def forbidden(*args, **kwargs):
    raise AssertionError("A read-only file check must not load the backend")
runner.HistoricalGPUBackend = forbidden
status = runner.main(["--project-root", "public", "--run-dir", "public", "--data-npz", "public",
                      "--schema", sys.argv[2], "--grouping", sys.argv[3], "--check-files"])
assert "numpy" not in sys.modules and "torch" not in sys.modules
raise SystemExit(status)
'''
    result = subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPTS), str(schema_path), str(MAPPING_PATH)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "FILES VERIFIED" in result.stdout
    assert list(tmp_path.iterdir()) == [schema_path]


def test_new_entry_point_produces_auditable_complete_generation(case, mapping, schema_path, tmp_path, monkeypatch):
    backend, historical, targets, _, _ = case
    backend.cached_targets = targets
    backend.provenance = {"public_fixture": True}
    backend.load_historical_samples = lambda: historical
    backend.verify_unchanged = lambda: {"public_fixture_unchanged": True}
    monkeypatch.setattr(runner, "verify_context", lambda *args: {"public_fixture": True})
    def make_backend(context, acknowledge_trusted_checkpoint, *, allow_oracle):
        assert acknowledge_trusted_checkpoint and not allow_oracle
        return backend
    monkeypatch.setattr(runner, "HistoricalGPUBackend", make_backend)
    out = tmp_path / "entrypoint_output"
    code = runner.main(["--project-root", "public", "--run-dir", "public", "--data-npz", "public",
                        "--schema", str(schema_path), "--grouping", str(MAPPING_PATH),
                        "--out", str(out), "--acknowledge-trusted-checkpoint"])
    assert code == 0
    completed = json.loads((out / "COMPLETED.json").read_text())
    results = json.loads((out / "results.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    assert completed["condition_count"] == 5 and completed["sample_count"] == 15
    assert plan["conditions"] == grouped.build_conditions()
    assert completed["grouping"] == plan["grouping"] == results["grouping"] == grouped.grouping_summary()
    assert len(completed["artifact_sha256"]) == 9
    assert len(plan["runner_source_sha256"]) == 4
    assert results["age_guidance"] is False and results["vocabulary_changed"] is False
    assert (out / "grouping.json").read_bytes() == MAPPING_PATH.read_bytes()
    assert not (out / "FAILED.json").exists()
    for name, digest in completed["artifact_sha256"].items():
        assert sweep.file_hash(out / name) == digest
