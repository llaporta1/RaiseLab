"""Test the real grouped completion/package gate with public software fixtures.

The FakeBackend generates deterministic arrays; analysis reports below are
explicit contract stubs. These tests do not access private records, initialize
CUDA, claim replay of the historical checkpoint, or bypass a production gate.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from test_guidance_sweep import CATEGORIES, SEEDS, FakeBackend, base_array, fixture_reference, historical_offsets, sweep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_prototype2_grouped_workflow as check
import prototype2_grouped_guidance as grouping
import run_prototype2_grouped_guidance as runner
import run_prototype2_grouped_diagnostics as grouped_analysis


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "slurm/prototype2_grouped_guidance.sbatch"
EXPECTED_MEMBERS = {
    "completion_summary.json",
    "generation/COMPLETED.json", "generation/preflight.json", "generation/plan.json",
    "generation/replay.json", "generation/results.json", "generation/summary.txt",
    "generation/sample_manifest.json", "generation/grouping.json", "generation/grouping_validation.json",
    "diagnostics/diagnostics.json", "diagnostics/metrics_per_draw.csv", "diagnostics/age_bin_contributions.csv",
    "diagnostics/pair_cell_errors.csv", "diagnostics/matched_cell_changes.csv",
    "diagnostics/real_real_controls.csv", "diagnostics/README.txt",
    "age_permutation/age_permutation.json", "age_permutation/metrics_per_draw.csv",
    "age_permutation/real_real_controls.csv", "age_permutation/README.txt",
    "grouped_diagnostics/grouped_diagnostics.json", "grouped_diagnostics/metrics_per_draw.csv",
    "grouped_diagnostics/matched_changes.csv", "grouped_diagnostics/real_real_controls.csv",
    "grouped_diagnostics/README.txt",
}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def source_files(mapping):
    return {key: {"path": str(ROOT / "scripts" / name), "sha256": check.sha256(ROOT / "scripts" / name)}
            for key, name in mapping.items()}


def generated_workflow(out):
    generation = out / "generation"
    generation.mkdir(parents=True)
    mapping_path = ROOT / "configs/prototype2/raise_occ8_ind16_v1.json"
    mapping = json.loads(mapping_path.read_text())
    backend = FakeBackend()
    targets = [np.arange(1, int(k) + 1, dtype=np.float64) for k in CATEGORIES]
    targets = [vector / vector.sum() for vector in targets]
    reference = fixture_reference(base_array(13026, 4096))
    offsets = historical_offsets(targets, reference)
    historical = {(arm, draw): backend.render(seed, 512, None if arm == "B_private" else offsets)
                  for arm in ("B_private", "C") for draw, seed in enumerate(SEEDS, 1)}
    report = sweep.run_sampling(backend, historical, targets, generation, mode="grouped", grouping=mapping)
    report.update({
        "inputs_unchanged": True,
        "input_checks": {"verified_files_unchanged": True, "frozen_model_unchanged": True,
                         "plain_model_tensors_unchanged": True},
        "runtime": {"checkpoint_sha256": check.CHECKPOINT_SHA256, "cached_target_sha256": check.TARGET_SHA256,
                    "model_state_sha256": report["model_sha256"], "oracle_authorized": False},
        "runner_source_sha256": runner.source_hashes(), "grouping": grouping.grouping_summary(),
        "age_guidance": False, "vocabulary_changed": False, "include_train_oracle": False,
        "generated_contract_fixture": True,
    })
    (generation / "grouping.json").write_bytes(mapping_path.read_bytes())
    write_json(generation / "grouping_validation.json", {
        "generated_contract_fixture": True, "mapping_id": grouping.GROUPING_ID,
        "mapping_sha256": grouping.GROUPING_SHA256, "schema_sha256": check.SCHEMA_SHA256,
        "actual_schema_file_checked": True, "exact_ordered_schema_match": True,
        "columns": {name: {**counts, "exact_ordered_schema_match": True, "one_group_per_code": True}
                    for name, counts in grouping.grouping_summary()["columns"].items()},
    })
    write_json(generation / "preflight.json", {"generated_contract_fixture": True})
    write_json(generation / "plan.json", runner.make_plan(runner.source_hashes()))
    write_json(generation / "results.json", report)
    (generation / "summary.txt").write_text(runner.summary(report))
    write_json(generation / "COMPLETED.json", {
        "status": "complete", "mode": "grouped", "replay_passed": True,
        "condition_count": 5, "sample_count": 15, "training_performed": False,
        "new_training_fits": 0, "new_marginal_releases": 0, "inputs_unchanged": True,
        "model_unchanged": True, "age_guidance": False, "grouping": grouping.grouping_summary(),
        "artifact_sha256": {name: check.sha256(generation / name) for name in check.GENERATION_ARTIFACTS},
    })
    manifest = generation / "sample_manifest.json"
    manifest_source = {"path": str(manifest), "sha256": check.sha256(manifest)}
    samples = [{**entry, "record_id": f"sample_{index:04d}", "rows": 512, "reference_rows": 512,
                "metrics": {"shuffle": {"repeats": 20}}} for index, entry in enumerate(report["samples"])]
    common = {
        "generated_contract_fixture": True, "status": "complete", "training_performed": False,
        "new_marginal_releases": 0, "samples": samples,
        "provenance": {"seed": 20261112, "files": {
            name: {"path": "/unused/public_fixture/" + name, "sha256": digest} for name, digest in check.INPUT_HASHES.items()}},
        "real_real": {"repeats": 20, "rows_per_side": 512, "within_repeat_disjoint": True,
                      "across_repeat_independent": False, "results": [{"generated_contract_fixture": True}] * 20},
    }
    diagnostics = copy.deepcopy(common)
    diagnostics["provenance"]["files"].update(source_files({
        "diagnostic_runner": "run_prototype2_diagnostics.py", "common_evaluator": "prototype2_evaluation.py",
        "relationship_evaluator": "prototype2_relationship_checks.py"}))
    diagnostics["provenance"]["files"]["samples_manifest"] = manifest_source
    diagnostics["unmatched_comparisons"] = []
    zero = {entry["draw_id"]: entry for entry in samples if entry["arm"] == "zero"}
    diagnostics["matched_comparisons"] = [{
        "baseline_record_id": zero[entry["draw_id"]]["record_id"], "candidate_record_id": entry["record_id"],
        "baseline_arm": "zero", "candidate_arm": entry["arm"], "candidate_target_id": entry["target_id"],
        "baseline_declared_target_id": None, "candidate_identifiers": {key: entry[key] for key in ("fit_id", "target_id", "draw_id")},
        "comparison_scope": "cached_target_guidance", "control_comparison_count": 4, "shared_control": True,
        "queries": [{"query": query} for query in ("RACE x HISPAN", "OCC x IND")],
    } for entry in samples if entry["arm"] != "zero"]
    age = copy.deepcopy(common)
    age.update(sample_count=15, permutation_type="AGE_only", permutation_repeats=20)
    age["provenance"]["files"].update(source_files({
        "runner": "run_prototype2_age_permutation.py", "common_evaluator": "prototype2_evaluation.py",
        "diagnostic_helpers": "run_prototype2_diagnostics.py", "input_gate": "check_prototype2_rivanna_inputs.py"}))
    age["provenance"]["sample_manifests"] = [manifest_source]
    grouped = copy.deepcopy(common)
    grouped.update(mode="grouped_diagnostics", condition_count=5, sample_count=15, new_training_fits=0,
                   age_guidance_performed=False, grouping=grouping.grouping_summary())
    grouped["provenance"]["files"].update(source_files({
        "runner": "run_prototype2_grouped_diagnostics.py", "common_evaluator": "prototype2_evaluation.py",
        "grouping_helpers": "prototype2_grouped_guidance.py"}))
    grouped["provenance"]["files"]["manifest"] = manifest_source
    grouped["provenance"]["files"]["grouping"] = {"path": str(generation / "grouping.json"), "sha256": grouping.GROUPING_SHA256}
    for index, sample in enumerate(grouped["samples"]):
        sample["metrics"] = {name: 1.5 - 0.1 * (index // 3) - 0.01 * metric_index
                             for metric_index, name in enumerate(sorted(check.GROUPED_METRICS))}
    grouped["matched_comparisons"] = grouped_analysis.matched_comparisons(grouped["samples"])
    grouped["comparison_counts"] = {"grouped_minus_fine": 6, "guided_minus_zero": 12}
    grouped["metric_definition"] = {"range": [0, 2], "lower_is_better": True, "resolutions": ["fine", "coarse"],
        "queries": [{"name": query, "columns": list(columns)} for query, columns in check.GROUPED_QUERIES]}
    grouped["reference"] = {"source": "full X_test", "rows": 512, "same_reference_for_all_conditions": True,
                            "evaluation_codes_sha256": "0" * 64}
    grouped["checks"] = {key: True for key in (
        "full_grid_verified", "sample_hashes_match", "sample_array_hashes_match", "exact_pairing",
        "coarsening_preserves_row_counts", "coarse_l1_not_above_fine", "inputs_unchanged")}
    for directory, name, value in (("diagnostics", "diagnostics.json", diagnostics),
                                   ("age_permutation", "age_permutation.json", age),
                                   ("grouped_diagnostics", "grouped_diagnostics.json", grouped)):
        (out / directory).mkdir()
        write_json(out / directory / name, value)
    for member in EXPECTED_MEMBERS - {"completion_summary.json"}:
        path = out / member
        if not path.exists():
            path.write_text("PUBLIC CONTRACT FIXTURE ONLY\n")
    (out / "private_checkpoint.pt").write_bytes(b"PUBLIC EXCLUSION TEST SENTINEL")
    write_json(generation / "dp_targets_01.json", {"public_exclusion_test_sentinel": True})
    return out


def execute_package(out):
    text = LAUNCHER.read_text()
    begin, end = "# BEGIN GROUPED POSTCHECKS AND PACKAGE", "# END GROUPED POSTCHECKS AND PACKAGE"
    assert text.count(begin) == text.count(end) == 1
    block = text.split(begin, 1)[1].split(end, 1)[0]
    prelude = "set -euo pipefail\nset -o noclobber\numask 077\ndie() { printf 'ERROR: %s\\n' \"$*\" >&2; exit 2; }\n"
    return subprocess.run(["bash", "-c", prelude + block], cwd=ROOT, text=True, capture_output=True,
                          env={**os.environ, "GUIDANCE_PYTHON": sys.executable, "RUN_OUT": str(out), "SLURM_JOB_ID": "999002"})


def refresh_generation_hashes(out):
    path = out / "generation/COMPLETED.json"
    complete = json.loads(path.read_text())
    complete["artifact_sha256"] = {name: check.sha256(out / "generation" / name) for name in check.GENERATION_ARTIFACTS}
    write_json(path, complete)


def test_actual_package_accepts_five_conditions_and_excludes_local_arrays_and_vectors(tmp_path):
    out = generated_workflow(tmp_path / "output")
    process = execute_package(out)
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads((out / "completion_summary.json").read_text())
    assert all(value is True for value in report["checks"].values())
    assert report["condition_count"] == 5 and report["sample_count"] == 15
    assert report["age_guidance"] is False
    assert (out / "COMPLETED.txt").is_file()
    with tarfile.open(out / "aggregate_reports.tar.gz", "r:gz") as archive:
        assert set(archive.getnames()) == EXPECTED_MEMBERS
        assert len(archive.getmembers()) == 26
        for member in archive.getmembers():
            assert member.isfile() and archive.extractfile(member).read() == (out / member.name).read_bytes()
            assert not member.name.endswith((".pt", ".npz", ".npy"))
            assert Path(member.name).name not in {"reference.json", "dp_targets_01.json"}


@pytest.mark.parametrize("mutation", ["missing_direct", "duplicate", "wrong_draw", "wrong_strength", "missing_metric", "wrong_delta"])
def test_incomplete_or_incorrect_grouped_contrasts_prevent_completion(tmp_path, mutation):
    out = generated_workflow(tmp_path / "output")
    path = out / "grouped_diagnostics/grouped_diagnostics.json"
    report = json.loads(path.read_text())
    pairs = report["matched_comparisons"]
    direct = next(pair for pair in pairs if pair["comparison_type"] == "grouped_minus_fine")
    if mutation == "missing_direct":
        pairs.remove(direct)
    elif mutation == "duplicate":
        pairs[-1] = copy.deepcopy(pairs[0])
    elif mutation == "wrong_draw":
        direct["baseline_record_id"] = "sample_0004"
    elif mutation == "wrong_strength":
        direct["strength"] = 1.0
    elif mutation == "missing_metric":
        direct["metrics"].pop("coarse/OCC x IND")
    else:
        direct["metrics"]["coarse/OCC x IND"]["candidate_minus_baseline"] += 0.1
    write_json(path, report)
    process = execute_package(out)
    assert process.returncode != 0
    assert "grouped_six_direct_and_twelve_zero_comparisons" in process.stderr
    assert not (out / "COMPLETED.txt").exists() and not (out / "aggregate_reports.tar.gz").exists()


@pytest.mark.parametrize("mutation", ["map", "grid", "replay", "source"])
def test_rehashed_generation_metadata_cannot_change_study_contract(tmp_path, mutation):
    out = generated_workflow(tmp_path / "output")
    generation = out / "generation"
    if mutation == "map":
        path = generation / "grouping.json"
        payload = json.loads(path.read_text())
        payload["mapping_id"] = "other_map"
        write_json(path, payload)
        expected_error = "grouping_identity_matches"
    elif mutation == "grid":
        for name in ("plan.json", "results.json"):
            path = generation / name
            payload = json.loads(path.read_text())
            payload["conditions"][-1]["strength"] = 2
            write_json(path, payload)
        expected_error = "prespecified_conditions_match"
    elif mutation == "replay":
        path = generation / "replay.json"
        payload = json.loads(path.read_text())
        payload["draws"][-1]["zero_rng_matches_b"] = False
        write_json(path, payload)
        expected_error = "all_three_B_C_and_zero_guidance_replays_pass"
    else:
        for name in ("plan.json", "results.json"):
            path = generation / name
            payload = json.loads(path.read_text())
            key = next(iter(payload["runner_source_sha256"]))
            payload["runner_source_sha256"][key] = "0" * 64
            write_json(path, payload)
        expected_error = "generation_source_hashes_match"
    refresh_generation_hashes(out)
    process = execute_package(out)
    assert process.returncode != 0 and expected_error in process.stderr
    assert not (out / "COMPLETED.txt").exists() and not (out / "aggregate_reports.tar.gz").exists()


def test_missing_common_zero_pair_and_changed_sample_prevent_completion(tmp_path):
    out = generated_workflow(tmp_path / "output")
    path = out / "diagnostics/diagnostics.json"
    report = json.loads(path.read_text())
    report["matched_comparisons"].pop()
    write_json(path, report)
    process = execute_package(out)
    assert process.returncode != 0 and "every_guided_draw_has_exact_zero_comparison" in process.stderr
    source = next((out / "generation/samples").glob("*.npz"))
    with source.open("ab") as handle:
        handle.write(b"PUBLIC TAMPER TEST")
    process = execute_package(out)
    assert process.returncode != 0 and "Sample byte hash" in process.stderr
    assert not (out / "COMPLETED.txt").exists()


def test_package_rejects_missing_report_and_refuses_overwrite(tmp_path):
    out = generated_workflow(tmp_path / "output")
    first = execute_package(out)
    assert first.returncode == 0, first.stderr
    saved = {name: (out / name).read_bytes() for name in ("completion_summary.json", "COMPLETED.txt", "aggregate_reports.tar.gz")}
    second = execute_package(out)
    assert second.returncode != 0
    assert all((out / name).read_bytes() == content for name, content in saved.items())
    missing_out = generated_workflow(tmp_path / "missing_output")
    (missing_out / "grouped_diagnostics/matched_changes.csv").unlink()
    missing = execute_package(missing_out)
    assert missing.returncode != 0 and "matched_changes.csv" in missing.stderr
    assert not (missing_out / "aggregate_reports.tar.gz").exists() and not (missing_out / "COMPLETED.txt").exists()


def test_launcher_syntax_and_login_execution_guard(tmp_path):
    syntax = subprocess.run(["bash", "-n", str(LAUNCHER)], text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr
    environment = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    process = subprocess.run(["bash", str(LAUNCHER)], cwd=tmp_path, env=environment, text=True, capture_output=True)
    assert process.returncode != 0 and "requires a Slurm allocation" in process.stderr
    assert not list(tmp_path.iterdir())
