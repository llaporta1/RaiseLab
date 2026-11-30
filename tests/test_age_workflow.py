"""Whole AGE workflow on public generated inputs, with no historical GPU claim.

The deterministic fake sampler/context validate orchestration contracts only.
The numerical AGE hook and target mechanism have separate focused tests. These
tests execute the real target cache, generation CLI, existing report writers,
AGE-effect comparison, completion checker, and shell archive block.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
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
import check_prototype2_age_guidance_workflow as completion
import prototype2_evaluation as evaluation
import prototype2_gpu_replay_backend as historical_backend
import prototype2_age_target as target
import run_prototype2_age_guidance as generation
import run_prototype2_age_guidance_comparison as comparison
import run_prototype2_age_permutation as age
import run_prototype2_diagnostics as common
import run_prototype2_guidance_sweep as sweep
from test_grouped_diagnostics import public_fixture
from test_guidance_sweep import base_array, fixture_reference, historical_offsets


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@pytest.fixture(scope="module")
def public_age_workflow(tmp_path_factory):
    from test_age_generation import AgeFakeBackend, fake_age_context
    directory = tmp_path_factory.mktemp("age_public_software_fixture")
    inputs = directory / "public_inputs"
    inputs.mkdir()
    fixture, input_gate, _, _, _ = public_fixture(inputs)
    out = directory / "workflow"
    cache = directory / "public_age_cache"
    backend = AgeFakeBackend()
    backend.fingerprint_value = hashlib.sha256(b"explicit_public_fixture_model").hexdigest()
    targets = [np.arange(1, count + 1, dtype=np.float64) for count in sweep.CATEGORIES]
    backend.cached_targets = [value / value.sum() for value in targets]
    reference = fixture_reference(base_array(sweep.REFERENCE_SEED, sweep.REFERENCE_ROWS))
    offsets = historical_offsets(backend.cached_targets, reference)
    historical = {(arm, draw): backend.render(seed, sweep.SAMPLE_ROWS, None if arm == "B_private" else offsets)
                  for arm in ("B_private", "C") for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1)}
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
    gate = {"project_root": str(inputs), "run_dir": str(inputs),
            "data_npz": str(fixture.data_npz), "schema": str(fixture.schema),
            "input_file_sha256": {str(fixture.data_npz): input_gate["data_npz_sha256"],
                                  str(fixture.schema): input_gate["schema_sha256"]},
            "public_software_fixture_only": True}
    original_sampling = generation.run_sampling

    def sample_with_public_context(*args, **kwargs):
        return original_sampling(*args, **kwargs, age_context=fake_age_context)

    def make_backend(context, acknowledge_trusted_checkpoint, *, allow_oracle):
        assert context == gate and acknowledge_trusted_checkpoint is True and allow_oracle is False
        return backend

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generation, "verify_context", lambda *args: copy.deepcopy(gate))
        patch.setattr(generation, "HistoricalGPUBackend", make_backend)
        patch.setattr(generation, "run_sampling", sample_with_public_context)
        assert generation.main([
            "--project-root", str(inputs), "--run-dir", str(inputs), "--data-npz", str(fixture.data_npz),
            "--schema", str(fixture.schema), "--age-target-cache", str(cache), "--out", str(out / "generation"),
            "--acknowledge-trusted-checkpoint",
        ]) == 0
    manifest = out / "generation/sample_manifest.json"
    base_args = ["--data-npz", str(fixture.data_npz), "--schema", str(fixture.schema),
                 "--samples-manifest", str(manifest), "--sample-rows", "512", "--real-real-repeats", "20",
                 "--seed", "20261112"]
    assert common.main([*base_args, "--shuffle-repeats", "20", "--out", str(out / "diagnostics")]) == 0
    assert age.main([*base_args, "--permutation-repeats", "20", "--public-fixture",
                     "--out", str(out / "age_permutation")]) == 0
    assert comparison.main([
        "--samples-manifest", str(manifest), "--diagnostics", str(out / "diagnostics/diagnostics.json"),
        "--age-permutation", str(out / "age_permutation/age_permutation.json"), "--out", str(out / "age_comparison"),
    ]) == 0
    return out, input_gate, cache


@pytest.fixture
def checked_workflow(public_age_workflow, monkeypatch):
    out, gate, _ = public_age_workflow
    monkeypatch.setattr(completion, "INPUT_HASHES", {"data_npz": gate["data_npz_sha256"], "schema": gate["schema_sha256"]})
    return out


@contextmanager
def changed_report(out, relative_path, mutate, *, generation_hashes=False):
    path = out / relative_path
    original = path.read_bytes()
    complete_path = out / "generation/COMPLETED.json"
    completion_original = complete_path.read_bytes()
    try:
        report = json.loads(original)
        mutate(report)
        write_json(path, report)
        if generation_hashes:
            complete = json.loads(complete_path.read_text())
            complete["artifact_sha256"] = {name: completion.sha256(out / "generation" / name)
                                          for name in completion.GENERATION_ARTIFACTS}
            write_json(complete_path, complete)
        yield
    finally:
        path.write_bytes(original)
        complete_path.write_bytes(completion_original)


def test_public_age_workflow_runs_target_generation_both_analyses_comparison_and_checker(checked_workflow):
    out = checked_workflow
    checked = completion.check_workflow(out)
    assert checked["status"] == "complete" and checked["mode"] == "age_guidance"
    assert checked["condition_count"] == 4 and checked["sample_count"] == 12
    assert checked["new_training_fits"] == 0 and checked["new_marginal_releases"] == 1
    assert checked["cached_age_target_releases_reused"] == 1
    assert checked["additional_age_epsilon"] == 1 / 6
    assert checked["checks"] and all(value is True for value in checked["checks"].values())
    common_report = json.loads((out / "diagnostics/diagnostics.json").read_text())
    age_report = json.loads((out / "age_permutation/age_permutation.json").read_text())
    compared = json.loads((out / "age_comparison/age_guidance_comparison.json").read_text())
    assert len(common_report["matched_comparisons"]) == 9
    assert compared["comparison_count"] == len(compared["matched_comparisons"]) == 6
    assert compared["metric_count"] == 119
    assert compared["new_data_measurement_performed"] is False
    assert compared["new_marginal_releases"] == 0
    assert compared["scope"]["confidence_intervals_computed"] is False
    assert compared["scope"]["between_fit_standard_deviation"] is None
    for sample, original in zip(compared["samples"], common_report["samples"]):
        copied = {key.removeprefix("common/"): value for key, value in sample["metrics"].items()
                  if key.startswith("common/")}
        assert copied == evaluation.flatten_metrics(original["metrics"])
        assert sample["rows"] == sample["reference_rows"] == 512
    for effect, baseline, candidate in comparison.AGE_EFFECTS:
        pairs = [pair for pair in compared["matched_comparisons"] if pair["effect"] == effect]
        assert len(pairs) == 3 and {pair["draw_id"] for pair in pairs} == {1, 2, 3}
        assert all(pair["baseline_arm"] == baseline and pair["candidate_arm"] == candidate for pair in pairs)
        assert compared["effect_summary"][effect]["matched_draws"] == 3
    for report in (common_report, age_report):
        assert len(report["real_real"]["results"]) == 20
        assert report["real_real"]["within_repeat_disjoint"] is True
        assert report["real_real"]["across_repeat_independent"] is False
    assert age_report["permutation_type"] == "AGE_only" and age_report["permutation_repeats"] == 20
    assert {path.name for path in (out / "age_comparison").iterdir()} == {
        "age_guidance_comparison.json", "metrics_per_draw.csv", "matched_changes.csv", "summary.csv", "README.txt"}


@pytest.mark.parametrize("mutation", ["missing_pair", "wrong_draw", "wrong_baseline", "missing_metric", "wrong_delta", "wrong_mean", "confidence_interval"])
def test_completion_rejects_changed_age_comparisons_and_summaries(checked_workflow, mutation):
    def mutate(report):
        pair = report["matched_comparisons"][0]
        if mutation == "missing_pair":
            report["matched_comparisons"].pop()
        elif mutation == "wrong_draw":
            pair["generation_seed"] += 100
        elif mutation == "wrong_baseline":
            pair["baseline_arm"] = "cached_all_s100"
        elif mutation == "missing_metric":
            pair["metrics"].pop("common/one_way/AGE")
        elif mutation == "wrong_delta":
            pair["metrics"]["common/one_way/AGE"]["candidate_minus_baseline"] += .01
        elif mutation == "wrong_mean":
            report["condition_summary"]["zero"]["metrics"]["common/one_way/AGE"]["mean"] += .01
        else:
            report["scope"]["confidence_intervals_computed"] = True
    with changed_report(checked_workflow, "age_comparison/age_guidance_comparison.json", mutate):
        with pytest.raises(ValueError, match="six_exact_age_effects_all_metrics_and_summaries_match"):
            completion.check_workflow(checked_workflow)


@pytest.mark.parametrize("mutation", ["stage_order", "zero_rng", "smoke_before_target", "smoke_categorical", "smoke_missing_hook", "two_releases"])
def test_rehashed_gate_metadata_cannot_skip_pre_target_checks(checked_workflow, mutation):
    def mutate(report):
        if mutation == "stage_order":
            report["stage_order"][2:4] = list(reversed(report["stage_order"][2:4]))
        elif mutation == "zero_rng":
            report["zero_age_replays"][2]["c_rng_matches"] = False
        elif mutation == "smoke_before_target":
            report["public_age_smoke"]["completed_before_target"] = False
        elif mutation == "smoke_categorical":
            report["public_age_smoke"]["categorical_strength"] = 0.0
        elif mutation == "smoke_missing_hook":
            report["public_age_smoke"]["audit"]["hook_calls"] -= 1
        else:
            report["age_target"]["new_release_count"] = 2
    with changed_report(checked_workflow, "generation/age_gates.json", mutate, generation_hashes=True):
        with pytest.raises(ValueError, match="AGE workflow completion checks failed"):
            completion.check_workflow(checked_workflow)


@pytest.mark.parametrize("mutation", ["epsilon", "probabilities", "wrong_source", "two_histograms"])
def test_receipt_requires_exact_mechanism_and_no_target_vector(public_age_workflow, mutation):
    out, gate, _ = public_age_workflow
    receipt = json.loads((out / "generation/age_target_receipt.json").read_text())
    if mutation == "epsilon":
        receipt["config"]["epsilon_marginals"] = 1.0
    elif mutation == "probabilities":
        receipt["probabilities"] = {"AGE": [1 / 9] * 9}
    elif mutation == "wrong_source":
        receipt["source_identity"]["age_target_module_sha256"] = "f" * 64
    else:
        receipt["release_count"] = 2
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(completion, "INPUT_HASHES", {"data_npz": gate["data_npz_sha256"], "schema": gate["schema_sha256"]})
        assert completion.receipt_valid(receipt) is False


@pytest.mark.parametrize("mutation", ["hook_calls", "prediction_count", "nonzero", "cap", "sigma", "raw_logits", "hook_removed"])
def test_every_active_age_audit_is_validated(public_age_workflow, mutation):
    out, _, _ = public_age_workflow
    result = json.loads((out / "generation/results.json").read_text())
    audit = copy.deepcopy(result["samples"][-1]["age_guidance_audit"])
    if mutation == "hook_calls":
        audit["hook_calls"] -= 1
    elif mutation == "prediction_count":
        audit["prediction_count"] -= 64
    elif mutation == "nonzero":
        audit["nonzero_adjustment_count"] = 0
    elif mutation == "cap":
        audit["max_abs_adjustment_encoded"] = .201
    elif mutation == "sigma":
        audit["min_sigma_encoded"] = float("nan")
    elif mutation == "raw_logits":
        audit["raw_logits_preserved"] = False
    else:
        audit["hook_removed"] = False
    assert completion.age_audit_valid(audit, active=True) is False


def test_common_registry_keeps_age_target_scopes_distinct():
    assert common.comparison_contract("age_only_s100") == ("cached_age_target_guidance", ("zero",))
    assert common.comparison_contract("cached_all_s100_age_s100") == ("cached_categorical_and_age_target_guidance", ("zero",))
    for unplanned in ("age_only_s050", "age_only_s200", "cached_all_s050_age_s100"):
        with pytest.raises(ValueError, match="Unsupported frozen"):
            common.comparison_contract(unplanned)


@pytest.mark.parametrize("mutation", ["missing_score", "outside_range", "nonfinite", "other_target"])
def test_hint_fit_comparison_requires_same_cached_target_and_valid_score(public_age_workflow, mutation):
    out, _, _ = public_age_workflow
    manifest = json.loads((out / "generation/sample_manifest.json").read_text())
    original = json.loads((out / "diagnostics/diagnostics.json").read_text())
    permuted = json.loads((out / "age_permutation/age_permutation.json").read_text())
    sample = manifest["samples"][0]  # AGE-off controls still use the shared evaluation target.
    if mutation == "missing_score":
        sample.pop("age_target_l1")
    elif mutation == "outside_range":
        sample["age_target_l1"] = 2.01
    elif mutation == "nonfinite":
        sample["age_target_l1"] = float("nan")
    else:
        sample["age_target_evaluation_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="AGE hint-fit score"):
        comparison.build_report(manifest, original, permuted)


def test_hint_fit_keeps_valid_floating_point_roundoff_without_clipping(public_age_workflow):
    out, _, _ = public_age_workflow
    manifest = json.loads((out / "generation/sample_manifest.json").read_text())
    original = json.loads((out / "diagnostics/diagnostics.json").read_text())
    permuted = json.loads((out / "age_permutation/age_permutation.json").read_text())
    value = 2.0000000000000004  # Valid all-tail L1 after floating-point summation.
    manifest["samples"][0]["age_target_l1"] = value
    report = comparison.build_report(manifest, original, permuted)
    assert report["samples"][0]["metrics"]["age_target_l1"] == value
    manifest["samples"][0]["age_target_l1"] = 2.0 + 3e-12
    with pytest.raises(ValueError, match="AGE hint-fit score"):
        comparison.build_report(manifest, original, permuted)


def test_actual_age_package_block_contains_only_27_aggregate_reports(public_age_workflow, tmp_path):
    out, gate, _ = public_age_workflow
    launcher = (ROOT / "slurm/prototype2_age_guidance.sbatch").read_text()
    begin, end = "# BEGIN AGE POSTCHECKS AND PACKAGE", "# END AGE POSTCHECKS AND PACKAGE"
    block = launcher.split(begin, 1)[1].split(end, 1)[0]
    # Test-only interpreter wrapper patches only the public input identities.
    # It then executes the production checker's actual CLI. No production flag
    # or caller-provided bypass is added to the launcher or checker.
    wrapper = tmp_path / "public_fixture_checker_python"
    wrapper.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
        "import check_prototype2_age_guidance_workflow as checker\n"
        f"checker.INPUT_HASHES = {{'data_npz': {gate['data_npz_sha256']!r}, 'schema': {gate['schema_sha256']!r}}}\n"
        "args = sys.argv[1:]\nassert args[0] == '-B' and args[1] == 'scripts/check_prototype2_age_guidance_workflow.py'\n"
        "raise SystemExit(checker.main(args[2:]))\n")
    wrapper.chmod(0o700)
    prelude = "set -euo pipefail\nset -o noclobber\numask 077\ndie() { printf 'ERROR: %s\\n' \"$*\" >&2; exit 2; }\n"
    process = subprocess.run(["bash", "-c", prelude + block], cwd=ROOT, text=True, capture_output=True,
                             env={**os.environ, "GUIDANCE_PYTHON": str(wrapper), "RUN_OUT": str(out), "SLURM_JOB_ID": "999004"})
    assert process.returncode == 0, process.stdout + process.stderr
    with tarfile.open(out / "aggregate_reports.tar.gz", "r:gz") as archive:
        assert len(archive.getmembers()) == 27
        assert len(set(archive.getnames())) == 27
        assert "generation/age_target_receipt.json" in archive.getnames()
        assert "age_comparison/summary.csv" in archive.getnames()
        assert "generation/reference.json" not in archive.getnames()
        for member in archive.getmembers():
            assert member.isfile() and archive.extractfile(member).read() == (out / member.name).read_bytes()
            assert not member.name.endswith((".npz", ".npy", ".pt"))
            assert Path(member.name).name not in {"target.json", "dp_targets_01.json", "CLAIMED.json"}
    assert "AGE" in (out / "COMPLETED.txt").read_text()
