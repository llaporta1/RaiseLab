"""Public IND-only integration and fail-closed completion checks.

FakeBackend uses deterministic public arrays and never loads a checkpoint,
private hint, or private record, or calls CUDA. Historical identity values in
its provenance are explicitly labeled test placeholders. Only test patches
substitute public input hashes; production entry points retain their gates.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_prototype2_grouped_workflow as completion
import prototype2_gpu_replay_backend as historical_backend
import run_prototype2_age_permutation as age
import run_prototype2_diagnostics as common
import run_prototype2_grouped_diagnostics as grouped
import run_prototype2_grouped_guidance as generation
import run_prototype2_guidance_sweep as sweep
from test_grouped_diagnostics import public_fixture
from test_guidance_sweep import FakeBackend, base_array, fixture_reference, historical_offsets


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@pytest.fixture(scope="module")
def ind_only_workflow(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ind_only_public_software_fixture")
    inputs = directory / "public_inputs"
    inputs.mkdir()
    fixture, gate, _, _, _ = public_fixture(inputs)
    out = directory / "public_workflow"
    backend = FakeBackend()
    backend.fingerprint_value = hashlib.sha256(b"explicit_public_fixture_model").hexdigest()
    targets = [np.arange(1, count + 1, dtype=np.float64) for count in sweep.CATEGORIES]
    backend.cached_targets = [value / value.sum() for value in targets]
    reference = fixture_reference(base_array(sweep.REFERENCE_SEED, sweep.REFERENCE_ROWS))
    offsets = historical_offsets(backend.cached_targets, reference)
    historical = {(arm, draw): backend.render(seed, sweep.SAMPLE_ROWS,
                                              None if arm == "B_private" else offsets)
                  for arm in ("B_private", "C")
                  for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1)}
    backend.load_historical_samples = lambda: historical
    backend.verify_unchanged = lambda: {
        "verified_files_unchanged": True, "frozen_model_unchanged": True,
        "plain_model_tensors_unchanged": True, "public_software_fixture_only": True,
    }
    backend.provenance = {
        "public_fixture": True, "artifact_identity_values_are_test_placeholders": True,
        "checkpoint_sha256": historical_backend.CHECKPOINT_SHA256,
        "cached_target_sha256": historical_backend.TARGET_SHA256,
        "model_state_sha256": backend.fingerprint(), "oracle_authorized": False,
    }

    def make_backend(context, acknowledge_trusted_checkpoint, *, allow_oracle):
        assert context == gate and acknowledge_trusted_checkpoint is True and allow_oracle is False
        return backend

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generation, "verify_context", lambda *args: dict(gate))
        patch.setattr(generation, "HistoricalGPUBackend", make_backend)
        assert generation.main([
            "--project-root", str(inputs), "--run-dir", str(inputs),
            "--data-npz", str(fixture.data_npz), "--schema", str(fixture.schema),
            "--grouping", str(fixture.grouping), "--grouping-scope", "ind_only",
            "--out", str(out / "generation"), "--acknowledge-trusted-checkpoint",
        ]) == 0

    manifest = out / "generation/sample_manifest.json"
    base_args = ["--data-npz", str(fixture.data_npz), "--schema", str(fixture.schema),
                 "--samples-manifest", str(manifest), "--sample-rows", "512",
                 "--real-real-repeats", "20", "--seed", "20261112"]
    assert common.main([*base_args, "--shuffle-repeats", "20", "--out", str(out / "diagnostics")]) == 0
    assert age.main([*base_args, "--permutation-repeats", "20", "--public-fixture",
                     "--out", str(out / "age_permutation")]) == 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(grouped.input_gate, "check_inputs", lambda *args: dict(gate))
        assert grouped.main([*base_args, "--grouping", str(out / "generation/grouping.json"),
                             "--grouping-scope", "ind_only",
                             "--out", str(out / "grouped_diagnostics")]) == 0
    return out, gate


@pytest.fixture
def checked_workflow(ind_only_workflow, monkeypatch):
    out, gate = ind_only_workflow
    monkeypatch.setattr(completion, "INPUT_HASHES", {"data_npz": gate["data_npz_sha256"],
                                                    "schema": gate["schema_sha256"]})
    monkeypatch.setattr(completion, "SCHEMA_SHA256", gate["schema_sha256"])
    return out


@contextmanager
def changed_report(out, relative_path, mutate, *, refresh_generation=False):
    path = out / relative_path
    original = path.read_bytes()
    complete_path = out / "generation/COMPLETED.json"
    completion_original = complete_path.read_bytes()
    try:
        report = json.loads(original)
        mutate(report)
        write_json(path, report)
        if refresh_generation:
            complete = json.loads(complete_path.read_text())
            complete["artifact_sha256"] = {
                name: completion.sha256(out / "generation" / name)
                for name in completion.GENERATION_ARTIFACTS}
            write_json(complete_path, complete)
        yield
    finally:
        path.write_bytes(original)
        complete_path.write_bytes(completion_original)


def test_ind_only_public_workflow_runs_all_real_reporters_and_completion_gate(checked_workflow):
    out = checked_workflow
    checked = completion.check_workflow(out, "ind_only")
    assert checked["status"] == "complete" and checked["mode"] == "grouped_ind_only"
    assert checked["condition_count"] == 5 and checked["sample_count"] == 15
    assert checked["grouping_scope"] == "ind_only" and checked["grouped_features"] == ["IND"]
    assert checked["age_guidance"] is False
    assert checked["checks"] and all(value is True for value in checked["checks"].values())
    assert checked["checks"]["non_ind_offsets_exactly_match_detailed"] is True

    generated = json.loads((out / "generation/results.json").read_text())
    complete = json.loads((out / "generation/COMPLETED.json").read_text())
    fine_report = json.loads((out / "diagnostics/diagnostics.json").read_text())
    broad_report = json.loads((out / "grouped_diagnostics/grouped_diagnostics.json").read_text())
    age_report = json.loads((out / "age_permutation/age_permutation.json").read_text())
    assert len(complete["artifact_sha256"]) == 9
    conditions = {condition["id"]: condition for condition in generated["conditions"]}
    for suffix in ("050", "100"):
        fine = conditions[f"cached_all_s{suffix}"]["offsets_sha256_by_feature"]
        candidate = conditions[f"cached_grouped_ind_all_s{suffix}"]["offsets_sha256_by_feature"]
        assert {key: value for key, value in fine.items() if key != "IND"} == {
            key: value for key, value in candidate.items() if key != "IND"}
    assert len(fine_report["matched_comparisons"]) == 12 and fine_report["unmatched_comparisons"] == []
    assert broad_report["comparison_counts"] == {"guided_minus_zero": 12, "grouped_minus_fine": 6}
    assert len(broad_report["matched_comparisons"]) == 18
    assert broad_report["mode"] == "grouped_ind_only"
    assert broad_report["scope"]["grouped_features"] == ["IND"]
    fine_by_id = {sample["record_id"]: sample for sample in fine_report["samples"]}
    for sample in broad_report["samples"]:
        common_sample = fine_by_id[sample["record_id"]]
        assert sample["sha256"] == common_sample["sha256"]
        common_pair = next(item for item in common_sample["pair_statistics"] if item["query"] == "OCC x IND")
        assert sample["metrics"]["fine/OCC x IND"] == common_pair["joint_l1"]
        assert len(sample["metrics"]) == 12
        assert len(sample["coarse_counts"]["OCC"]) == 8
        assert len(sample["coarse_counts"]["IND"]) == 16
        assert sample["grouped_features"] == (["IND"] if sample["guidance_resolution"] == "grouped_ind" else [])
        for name in ("OCC", "IND", "OCC x IND"):
            assert int(np.asarray(sample["coarse_counts"][name]).sum()) == 512
    assert age_report["public_fixture"] is True and age_report["permutation_type"] == "AGE_only"
    assert age_report["permutation_repeats"] == 20 and age_report["sample_count"] == 15
    for report in (fine_report, broad_report, age_report):
        assert report["training_performed"] is False and report["new_marginal_releases"] == 0
        assert len(report["real_real"]["results"]) == 20
        assert report["real_real"]["within_repeat_disjoint"] is True
        assert report["real_real"]["across_repeat_independent"] is False
    assert "Only IND guidance is grouped" in (out / "grouped_diagnostics/README.txt").read_text()
    with pytest.raises(ValueError):
        completion.check_workflow(out)  # The older OCC+IND experiment stays distinct.


@pytest.mark.parametrize("feature", ["SEX", "RACE", "HISPAN", "EDUCD", "OCC"])
@pytest.mark.parametrize("suffix", ["050", "100"])
def test_rehashed_changed_non_ind_offset_prevents_completion(checked_workflow, feature, suffix):
    def mutate(report):
        candidate = next(condition for condition in report["conditions"]
                         if condition["id"] == f"cached_grouped_ind_all_s{suffix}")
        candidate["offsets_sha256_by_feature"][feature] = "f" * 64
    with changed_report(checked_workflow, "generation/results.json", mutate, refresh_generation=True):
        with pytest.raises(ValueError, match="non_ind_offsets_exactly_match_detailed"):
            completion.check_workflow(checked_workflow, "ind_only")


@pytest.mark.parametrize("mutation", ["missing", "extra", "invalid", "duplicate_id"])
def test_offset_identity_gate_requires_complete_valid_six_feature_hashes(ind_only_workflow, mutation):
    out, _ = ind_only_workflow
    conditions = json.loads((out / "generation/results.json").read_text())["conditions"]
    if mutation == "missing":
        conditions[-1]["offsets_sha256_by_feature"].pop("IND")
    elif mutation == "extra":
        conditions[-1]["offsets_sha256_by_feature"]["AGE"] = "0" * 64
    elif mutation == "invalid":
        conditions[-1]["offsets_sha256_by_feature"]["IND"] = "not-a-byte-hash"
    else:
        conditions[-1]["id"] = conditions[0]["id"]
    assert completion.non_ind_offsets_match(conditions) is False


@pytest.mark.parametrize("relative_path", [
    "generation/plan.json", "generation/results.json", "generation/COMPLETED.json",
    "grouped_diagnostics/grouped_diagnostics.json",
])
def test_rehashed_wrong_global_grouping_scope_prevents_completion(checked_workflow, relative_path):
    def mutate(report):
        report["grouped_features"] = ["OCC", "IND"]
    with changed_report(checked_workflow, relative_path, mutate,
                        refresh_generation=relative_path.startswith("generation/")):
        with pytest.raises(ValueError, match="ind_only_grouping_scope_matches"):
            completion.check_workflow(checked_workflow, "ind_only")


@pytest.mark.parametrize("mutation", ["missing_pair", "wrong_draw", "old_study", "missing_metric", "wrong_delta"])
def test_direct_ind_comparisons_are_complete_and_same_draw_same_resolution(checked_workflow, mutation):
    def mutate(report):
        direct = next(pair for pair in report["matched_comparisons"]
                      if pair["comparison_type"] == "grouped_minus_fine")
        if mutation == "missing_pair":
            report["matched_comparisons"].remove(direct)
        elif mutation == "wrong_draw":
            direct["generation_seed"] += 100
        elif mutation == "old_study":
            direct["candidate_arm"] = "cached_grouped_occ_ind_all_s050"
        elif mutation == "missing_metric":
            direct["metrics"].pop("fine/AGE x OCC x IND")
        else:
            direct["metrics"]["coarse/IND"]["candidate_minus_baseline"] += .1
    with changed_report(checked_workflow, "grouped_diagnostics/grouped_diagnostics.json", mutate):
        with pytest.raises(ValueError, match="grouped_six_direct_and_twelve_zero_comparisons"):
            completion.check_workflow(checked_workflow, "ind_only")


def test_actual_ind_only_package_gate_accepts_new_study_and_only_26_reports(tmp_path):
    # Reuse the explicitly labeled contract-stub fixture for a separate shell
    # packaging test. Generation still executes the actual IND-only sampling
    # implementation with FakeBackend. The integration above uses all three real
    # reporters; these stub reports test only the archive/completion contract.
    from test_grouped_workflow import EXPECTED_MEMBERS, generated_workflow
    run_sampling = sweep.run_sampling
    make_plan = generation.make_plan
    matched_comparisons = grouped.matched_comparisons

    def ind_sampling(*args, **kwargs):
        kwargs["mode"] = "grouped_ind_only"
        return run_sampling(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sweep, "run_sampling", ind_sampling)
        patch.setattr(generation, "make_plan", lambda sources: make_plan(sources, "ind_only"))
        patch.setattr(grouped, "matched_comparisons", lambda samples: matched_comparisons(samples, "ind_only"))
        out = generated_workflow(tmp_path / "ind_only_contract_fixture")
    for name in ("generation/COMPLETED.json", "grouped_diagnostics/grouped_diagnostics.json"):
        path = out / name
        report = json.loads(path.read_text())
        report.update(mode="grouped_ind_only", grouping_scope="ind_only", grouped_features=["IND"])
        if name.startswith("grouped_diagnostics/"):
            report["scope"] = {"grouping_scope": "ind_only", "grouped_features": ["IND"]}
        write_json(path, report)
    launcher = (ROOT / "slurm/prototype2_ind_only_guidance.sbatch").read_text()
    begin, end = "# BEGIN GROUPED POSTCHECKS AND PACKAGE", "# END GROUPED POSTCHECKS AND PACKAGE"
    block = launcher.split(begin, 1)[1].split(end, 1)[0]
    prelude = "set -euo pipefail\nset -o noclobber\numask 077\ndie() { printf 'ERROR: %s\\n' \"$*\" >&2; exit 2; }\n"
    process = subprocess.run(["bash", "-c", prelude + block], cwd=ROOT, text=True, capture_output=True,
                             env={**os.environ, "GUIDANCE_PYTHON": sys.executable,
                                  "RUN_OUT": str(out), "SLURM_JOB_ID": "999003"})
    assert process.returncode == 0, process.stdout + process.stderr
    checked = json.loads((out / "completion_summary.json").read_text())
    assert checked["mode"] == "grouped_ind_only" and checked["grouped_features"] == ["IND"]
    assert all(value is True for value in checked["checks"].values())
    assert "IND-only" in (out / "COMPLETED.txt").read_text()
    with tarfile.open(out / "aggregate_reports.tar.gz", "r:gz") as archive:
        assert set(archive.getnames()) == EXPECTED_MEMBERS and len(archive.getmembers()) == 26
        for member in archive.getmembers():
            assert member.isfile() and archive.extractfile(member).read() == (out / member.name).read_bytes()
            assert not member.name.endswith((".pt", ".npz", ".npy"))
            assert Path(member.name).name not in {"reference.json", "dp_targets_01.json"}
