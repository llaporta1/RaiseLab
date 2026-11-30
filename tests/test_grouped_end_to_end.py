"""One public software-fixture integration of generation, all analyses, and checks.

The deterministic FakeBackend never loads a private record, private hint, or
checkpoint and never calls CUDA. Historical identity values in its provenance
are explicitly labeled test placeholders. Only unittest patches substitute
public input verification; production CLI gates and pinned identities remain
unchanged. Passing this test does not establish historical CUDA replay or a
research result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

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


def test_public_grouped_workflow_runs_all_real_reporters_and_completion_gate(tmp_path, monkeypatch):
    inputs = tmp_path / "public_inputs"
    inputs.mkdir()
    fixture, gate, _, _, _ = public_fixture(inputs)
    out = tmp_path / "public_workflow"
    generation_out = out / "generation"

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

    with monkeypatch.context() as patch:
        patch.setattr(generation, "verify_context", lambda *args: dict(gate))
        patch.setattr(generation, "HistoricalGPUBackend", make_backend)
        assert generation.main([
            "--project-root", str(inputs), "--run-dir", str(inputs),
            "--data-npz", str(fixture.data_npz), "--schema", str(fixture.schema),
            "--grouping", str(fixture.grouping), "--out", str(generation_out),
            "--acknowledge-trusted-checkpoint",
        ]) == 0

    manifest = generation_out / "sample_manifest.json"
    base_args = ["--data-npz", str(fixture.data_npz), "--schema", str(fixture.schema),
                 "--samples-manifest", str(manifest), "--sample-rows", "512",
                 "--real-real-repeats", "20", "--seed", "20261112"]
    assert common.main([*base_args, "--shuffle-repeats", "20", "--out", str(out / "diagnostics")]) == 0
    assert age.main([*base_args, "--permutation-repeats", "20", "--public-fixture",
                     "--out", str(out / "age_permutation")]) == 0
    with monkeypatch.context() as patch:
        # There is intentionally no corresponding production CLI bypass.
        patch.setattr(grouped.input_gate, "check_inputs", lambda *args: dict(gate))
        assert grouped.main([*base_args, "--grouping", str(generation_out / "grouping.json"),
                             "--out", str(out / "grouped_diagnostics")]) == 0

    with monkeypatch.context() as patch:
        patch.setattr(completion, "INPUT_HASHES", {"data_npz": gate["data_npz_sha256"],
                                                  "schema": gate["schema_sha256"]})
        patch.setattr(completion, "SCHEMA_SHA256", gate["schema_sha256"])
        checked = completion.check_workflow(out)
    assert checked["status"] == "complete"
    assert checked["condition_count"] == 5 and checked["sample_count"] == 15
    assert checked["checks"] and all(value is True for value in checked["checks"].values())

    complete = json.loads((generation_out / "COMPLETED.json").read_text())
    fine_report = json.loads((out / "diagnostics/diagnostics.json").read_text())
    broad_report = json.loads((out / "grouped_diagnostics/grouped_diagnostics.json").read_text())
    age_report = json.loads((out / "age_permutation/age_permutation.json").read_text())
    assert len(complete["artifact_sha256"]) == 9
    assert len(fine_report["matched_comparisons"]) == 12
    assert fine_report["unmatched_comparisons"] == []
    assert broad_report["comparison_counts"] == {"guided_minus_zero": 12, "grouped_minus_fine": 6}
    assert len(broad_report["matched_comparisons"]) == 18
    fine_by_id = {sample["record_id"]: sample for sample in fine_report["samples"]}
    for sample in broad_report["samples"]:
        common_sample = fine_by_id[sample["record_id"]]
        assert sample["sha256"] == common_sample["sha256"]
        common_pair = next(item for item in common_sample["pair_statistics"] if item["query"] == "OCC x IND")
        assert sample["metrics"]["fine/OCC x IND"] == common_pair["joint_l1"]
        for name in ("OCC", "IND", "OCC x IND"):
            assert int(np.asarray(sample["coarse_counts"][name]).sum()) == 512
    assert age_report["public_fixture"] is True and age_report["permutation_type"] == "AGE_only"
    assert age_report["permutation_repeats"] == 20 and age_report["sample_count"] == 15
    assert age_report["training_performed"] is False and age_report["new_marginal_releases"] == 0
    for report in (fine_report, broad_report, age_report):
        assert len(report["real_real"]["results"]) == 20
        assert report["real_real"]["within_repeat_disjoint"] is True
        assert report["real_real"]["across_repeat_independent"] is False
