"""Public-fixture contracts for grouping IND while retaining detailed OCC.

No test loads original private records, hints, a GPU checkpoint, or CUDA. The
entry-point mocks live only inside the test; production file gates are intact.
"""
from __future__ import annotations

import copy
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
from test_grouped_guidance import MAPPING_PATH, mapping, schema_path
from test_guidance_sweep import case, historical_offsets, assert_failed_before_grid


def test_ind_only_grid_keeps_detailed_controls_and_old_default():
    conditions = grouped.build_conditions("ind_only")
    assert [c["id"] for c in conditions] == [
        "zero", "cached_all_s050", "cached_all_s100",
        "cached_grouped_ind_all_s050", "cached_grouped_ind_all_s100"]
    assert [c["guidance_resolution"] for c in conditions] == [
        "none", "fine", "fine", "grouped_ind", "grouped_ind"]
    assert [c["strength"] for c in conditions] == [0, .5, 1, .5, 1]
    assert all(c["active_features"] == list(sweep.FEATURES[1:]) for c in conditions[1:])
    assert grouped.grouped_features("ind_only") == ["IND"]
    assert grouped.mode_for_scope("ind_only") == "grouped_ind_only"
    assert grouped.build_conditions() == grouped.build_conditions("occ_ind")
    assert grouped.build_conditions()[:3] == conditions[:3]
    assert grouped.build_conditions()[3]["id"] == "cached_grouped_occ_ind_all_s050"
    assert grouped.mode_for_scope() == "grouped"


@pytest.mark.parametrize("scope", ["IND", "occ_only", "all", None, []])
def test_unknown_grouping_scope_is_rejected(scope):
    with pytest.raises(ValueError, match="Unknown grouping scope"):
        grouped.build_conditions(scope)


@pytest.mark.parametrize("strength,index", [(.5, 3), (1., 4)])
def test_only_ind_is_aggregated_before_log_and_other_five_offsets_are_exact(case, mapping, strength, index):
    _, _, targets, reference, _ = case
    before = copy.deepcopy((targets, reference, mapping))
    shapes = []

    def observed(target, ref, **kwargs):
        shapes.append(([len(v) for v in target], [len(v) for v in ref]))
        return historical_offsets(target, ref, **kwargs)

    condition = grouped.build_conditions("ind_only")[index]
    actual = grouped.make_condition_offsets(condition, targets, reference, observed,
                                            mapping, grouping_scope="ind_only")
    fine = historical_offsets(targets, reference, strength)
    assert shapes == [([3, 9, 6, 44, 531, 266], [3, 9, 6, 44, 531, 266]),
                      ([3, 9, 6, 44, 531, 16], [3, 9, 6, 44, 531, 16])]
    assert all(actual[j].tobytes() == fine[j].tobytes() for j in range(5))
    lookup = np.asarray(mapping["columns"]["IND"]["index_to_group"])
    target_sums = np.array([targets[5][lookup == g].sum() for g in range(16)])
    reference_sums = np.array([reference[5][lookup == g].sum() for g in range(16)])
    expected = strength * np.clip(np.log(np.maximum(target_sums, 1e-8)) -
                                  np.log(np.maximum(reference_sums, 1e-8)), -2, 2)
    np.testing.assert_allclose(actual[5], expected[lookup], rtol=0, atol=2e-14)
    assert actual[5].shape == (266,)
    assert all(len(np.unique(actual[5][lookup == group])) == 1 for group in range(16))
    assert np.max(np.abs(actual[5] - fine[5])) > .01
    for left, right in zip(before[0] + before[1], targets + reference):
        assert left.tobytes() == right.tobytes()
    assert before[2] == mapping


def test_ind_only_keeps_within_occupation_group_detail(case, mapping):
    _, _, targets, reference, _ = case
    lookup = np.asarray(mapping["columns"]["OCC"]["index_to_group"])
    reference[4] = np.full(531, 1 / 531)
    targets[4] = reference[4].copy()
    a, b = np.flatnonzero(lookup == 1)[:2]
    targets[4][a] *= 1.8
    targets[4][b] *= .2
    actual = grouped.make_condition_offsets(grouped.build_conditions("ind_only")[4],
        targets, reference, historical_offsets, mapping, grouping_scope="ind_only")
    fine = historical_offsets(targets, reference, 1.)
    assert actual[4].tobytes() == fine[4].tobytes()
    assert actual[4][a] > .5 and actual[4][b] < -1.5
    original_grouped = grouped.make_condition_offsets(grouped.build_conditions()[4],
        targets, reference, historical_offsets, mapping)
    np.testing.assert_allclose(original_grouped[4], 0, rtol=0, atol=2e-14)


def test_scope_and_condition_ids_cannot_be_mixed(case, mapping):
    _, _, targets, reference, _ = case
    with pytest.raises(ValueError, match="Unplanned"):
        grouped.make_condition_offsets(grouped.build_conditions()[3], targets, reference,
            historical_offsets, mapping, grouping_scope="ind_only")
    with pytest.raises(ValueError, match="Unplanned"):
        grouped.make_condition_offsets(grouped.build_conditions("ind_only")[3], targets,
            reference, historical_offsets, mapping)


def test_ind_only_generation_keeps_all_replays_and_other_feature_hashes(case, mapping):
    backend, historical, targets, reference, out = case
    result = sweep.run_sampling(backend, historical, targets, out,
                                mode="grouped_ind_only", grouping=mapping)
    assert result["mode"] == "grouped_ind_only"
    assert result["grouping_scope"] == result["scope"]["grouping_scope"] == "ind_only"
    assert result["grouped_features"] == result["scope"]["grouped_features"] == ["IND"]
    assert result["condition_count"] == 5 and result["sample_count"] == 15
    assert len(backend.before_first_save) == 10
    assert len(backend.calls) == 19
    assert sum(r["reused_successful_replay"] for r in result["samples"]) == 6
    assert result["new_training_fits"] == result["new_marginal_releases"] == 0
    conditions = {c["id"]: c for c in result["conditions"]}
    for suffix in ("050", "100"):
        detailed = conditions[f"cached_all_s{suffix}"]["offsets_sha256_by_feature"]
        ind_only = conditions[f"cached_grouped_ind_all_s{suffix}"]["offsets_sha256_by_feature"]
        assert set(detailed) == set(ind_only) == set(sweep.FEATURES[1:])
        assert all(ind_only[name] == detailed[name] for name in sweep.FEATURES[1:-1])
        assert ind_only["IND"] != detailed["IND"]
    for record in result["samples"]:
        condition = conditions[record["arm"]]
        offsets = grouped.make_condition_offsets(condition, targets, reference,
            historical_offsets, mapping, grouping_scope="ind_only")
        assert record["grouping_scope"] == "ind_only"
        assert record["grouped_features"] == (["IND"]
            if condition["guidance_resolution"] == "grouped_ind" else [])
        with np.load(record["path"], allow_pickle=False) as archive:
            value = archive["X_synthetic"]
        expected = backend.render(record["generation_seed"], 512, offsets)
        assert value.tobytes() == expected.tobytes()
        assert all(condition["offsets_sha256_by_feature"][name] == sweep.array_hash(vector)
                   for name, vector in zip(sweep.FEATURES[1:], offsets))
    manifest = json.loads((out / "sample_manifest.json").read_text())
    assert manifest["samples"] == result["samples"]
    assert manifest["scope"]["age_guidance"] is False


def test_ind_only_zero_rng_failure_stops_before_any_grid_output(case, mapping):
    backend, historical, targets, _, out = case
    backend.mismatch_zero_rng = True
    with pytest.raises(sweep.ReplayMismatch):
        sweep.run_sampling(backend, historical, targets, out,
                           mode="grouped_ind_only", grouping=mapping)
    assert_failed_before_grid(case)


def test_ind_only_check_files_has_no_numerical_import_or_backend(schema_path, tmp_path):
    code = '''
import sys
sys.path.insert(0, sys.argv[1])
import run_prototype2_grouped_guidance as runner
runner.verify_context = lambda *args: {"public_fixture_verification": True}
def forbidden(*args, **kwargs):
    raise AssertionError("File check must not initialize the GPU backend")
runner.HistoricalGPUBackend = forbidden
status = runner.main(["--project-root", "public", "--run-dir", "public", "--data-npz", "public",
    "--schema", sys.argv[2], "--grouping", sys.argv[3], "--check-files", "--grouping-scope", "ind_only"])
assert "numpy" not in sys.modules and "torch" not in sys.modules
raise SystemExit(status)
'''
    result = subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPTS),
                              str(schema_path), str(MAPPING_PATH)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "IND-only guidance" in result.stdout and "OCC keeps its detailed guidance" in result.stdout
    assert list(tmp_path.iterdir()) == [schema_path]


def test_ind_only_entry_point_writes_all_generation_artifacts(case, schema_path, tmp_path, monkeypatch):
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
    out = tmp_path / "ind_only_output"
    assert runner.main(["--project-root", "public", "--run-dir", "public", "--data-npz", "public",
        "--schema", str(schema_path), "--grouping", str(MAPPING_PATH), "--out", str(out),
        "--grouping-scope", "ind_only", "--acknowledge-trusted-checkpoint"]) == 0
    reports = {name: json.loads((out / name).read_text()) for name in
               ("plan.json", "results.json", "COMPLETED.json", "sample_manifest.json")}
    for name in ("plan.json", "results.json", "COMPLETED.json"):
        assert reports[name]["mode"] == "grouped_ind_only"
        assert reports[name]["grouping_scope"] == "ind_only"
        assert reports[name]["grouped_features"] == ["IND"]
    assert reports["plan.json"]["conditions"] == grouped.build_conditions("ind_only")
    assert reports["results.json"]["sample_count"] == 15
    assert reports["results.json"]["samples"] == reports["sample_manifest.json"]["samples"]
    complete = reports["COMPLETED.json"]
    assert len(complete["artifact_sha256"]) == 9
    assert all(sweep.file_hash(out / name) == digest for name, digest in complete["artifact_sha256"].items())
    assert "OCC and the other four categorical offsets are identical" in (out / "summary.txt").read_text()
    assert complete["age_guidance"] is False and complete["new_marginal_releases"] == 0
