#!/usr/bin/env python3
"""Check the separate four-arm AGE pilot before packaging aggregate reports.

This gate uses saved identities and diagnostics. It imports no numerical
library, opens no private target payload, and performs no new data measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from check_prototype2_grouped_workflow import (
    diagnostic_source_hashes_match, integer_equals, read_json, regular_file,
    require, sha256, source_hashes_match, valid_digest,
)
from prototype2_gpu_replay_backend import DATA_SHA256, SCHEMA_SHA256, CHECKPOINT_SHA256, TARGET_SHA256
import prototype2_age_guidance as age_method
import prototype2_age_target as target
import run_prototype2_age_guidance_comparison as comparison


INPUT_HASHES = {"data_npz": DATA_SHA256, "schema": SCHEMA_SHA256}
GENERATION_ARTIFACTS = (
    "preflight.json", "plan.json", "replay.json", "age_gates.json", "age_target_receipt.json",
    "reference.json", "source_provenance.json", "results.json", "sample_manifest.json", "summary.txt",
)
STAGE_ORDER = ["historical_replay", "zero_age_replay", "public_age_smoke", "age_target", "generation"]
SOURCE_NAMES = ("run_prototype2_age_guidance.py", "prototype2_age_guidance.py", "prototype2_age_target.py",
                "run_prototype2_guidance_sweep.py", "prototype2_gpu_replay_backend.py")
RECEIPT_KEYS = {"format_version", "status", "created_at_utc", "mechanism", "release_count", "target_sha256",
                "claim_sha256", "config_sha256", "config", "input_identity", "source_identity"}


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def age_audit_valid(audit, *, active):
    if not isinstance(audit, dict) or not (
            audit.get("method_id") == age_method.METHOD_ID and audit.get("active") is active
            and audit.get("hook_removed") is True and audit.get("raw_logits_preserved") is True):
        return False
    counts = ("hook_calls", "prediction_count", "nonzero_adjustment_count", "clipped_adjustment_count")
    if any(type(audit.get(key)) is not int or audit[key] < 0 for key in counts):
        return False
    if not active:
        return (audit.get("strength") == 0.0 and audit.get("hook_registered") is False
                and all(audit[key] == 0 for key in counts)
                and audit.get("max_abs_adjustment_encoded") == audit.get("max_abs_raw_adjustment_encoded") == 0.0
                and audit.get("min_sigma_encoded") is None and audit.get("max_sigma_encoded") is None)
    expected_hooks = 8 * (50 + 49)
    minimum, maximum = audit.get("min_sigma_encoded"), audit.get("max_sigma_encoded")
    adjustment, raw = audit.get("max_abs_adjustment_encoded"), audit.get("max_abs_raw_adjustment_encoded")
    return (audit.get("strength") == 1.0 and audit.get("hook_registered") is True
            and audit["hook_calls"] == expected_hooks and audit["prediction_count"] == expected_hooks * 64
            and 0 < audit["nonzero_adjustment_count"] <= audit["prediction_count"]
            and audit["clipped_adjustment_count"] <= audit["prediction_count"]
            and finite_number(adjustment) and 0 < adjustment <= age_method.AGE_ADJUSTMENT_CAP_ENCODED
            and finite_number(raw) and raw >= adjustment
            and finite_number(minimum) and finite_number(maximum) and 0 < minimum <= maximum)


def receipt_valid(receipt):
    config = target.target_config()
    config_bytes = (json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    return (set(receipt) == RECEIPT_KEYS and integer_equals(receipt.get("format_version"), 1)
            and receipt.get("status") == "complete" and receipt.get("mechanism") == target.MECHANISM
            and integer_equals(receipt.get("release_count"), 1)
            and all(valid_digest(receipt.get(key)) for key in ("target_sha256", "claim_sha256", "config_sha256"))
            and receipt.get("config") == config
            and receipt["config_sha256"] == hashlib.sha256(config_bytes).hexdigest()
            and receipt.get("input_identity") == {"data_npz_sha256": INPUT_HASHES["data_npz"],
                                                  "schema_sha256": INPUT_HASHES["schema"]}
            and receipt.get("source_identity") == target.current_source_identity()
            and isinstance(receipt.get("created_at_utc"), str) and bool(receipt["created_at_utc"]))


def common_pairs_complete(report):
    records, pairs = report.get("samples", []), report.get("matched_comparisons", [])
    if len(records) != 12 or len(pairs) != 9 or report.get("unmatched_comparisons") != []:
        return False
    lookup = {sample.get("record_id"): sample for sample in records}
    identities = {(sample.get("arm"), sample.get("draw_id")): sample for sample in records}
    grid = {(condition["id"], draw) for condition in comparison.CONDITIONS for draw in comparison.GENERATION_SEEDS}
    if len(lookup) != 12 or len(identities) != 12 or set(identities) != grid:
        return False
    scopes = {"cached_all_s100": "cached_target_guidance", "age_only_s100": "cached_age_target_guidance",
              "cached_all_s100_age_s100": "cached_categorical_and_age_target_guidance"}
    expected = {(identities["zero", sample["draw_id"]]["record_id"], sample["record_id"])
                for sample in records if sample["arm"] != "zero"}
    seen = set()
    for pair in pairs:
        key = (pair.get("baseline_record_id"), pair.get("candidate_record_id"))
        if key not in expected or key in seen:
            return False
        seen.add(key)
        baseline, candidate = lookup[key[0]], lookup[key[1]]
        if (pair.get("baseline_arm") != "zero" or pair.get("candidate_arm") != candidate["arm"]
                or pair.get("comparison_scope") != scopes[candidate["arm"]]
                or pair.get("candidate_identifiers") != {field: candidate[field] for field in ("fit_id", "target_id", "draw_id")}
                or pair.get("candidate_target_id") != candidate["target_id"]
                or pair.get("baseline_declared_target_id") is not None
                or baseline["fit_id"] != candidate["fit_id"] or baseline["draw_id"] != candidate["draw_id"]
                or baseline["rows"] != candidate["rows"]
                or not integer_equals(pair.get("control_comparison_count"), 3) or pair.get("shared_control") is not True):
            return False
        queries = pair.get("queries", [])
        if len(queries) != 2 or {query.get("query") for query in queries} != {"RACE x HISPAN", "OCC x IND"}:
            return False
    return seen == expected


def check_workflow(out):
    # The generation entry point exposes a stdlib-only fixed plan.
    from run_prototype2_age_guidance import build_conditions
    out = Path(out).resolve(strict=True)
    generation = out / "generation"
    complete = read_json(generation / "COMPLETED.json", out)
    plan = read_json(generation / "plan.json", out)
    replay = read_json(generation / "replay.json", out)
    gates = read_json(generation / "age_gates.json", out)
    receipt = read_json(generation / "age_target_receipt.json", out)
    reference = read_json(generation / "reference.json", out)
    provenance = read_json(generation / "source_provenance.json", out)
    results = read_json(generation / "results.json", out)
    manifest_path = generation / "sample_manifest.json"
    manifest = read_json(manifest_path, out)
    diagnostic_path = out / "diagnostics/diagnostics.json"
    permutation_path = out / "age_permutation/age_permutation.json"
    diagnostics = read_json(diagnostic_path, out)
    permutation = read_json(permutation_path, out)
    compared = read_json(out / "age_comparison/age_guidance_comparison.json", out)
    expected_conditions = build_conditions()
    expected_by_id = {condition["id"]: condition for condition in expected_conditions}
    condition_keys = tuple(expected_conditions[0])
    samples = manifest.get("samples", [])
    require(isinstance(samples, list), "Manifest samples must be a list")
    new_releases = results.get("new_marginal_releases")
    checks = {
        "generation_complete": complete.get("status") == results.get("status") == "complete",
        "mode_matches": all(report.get("mode") == "age_guidance" for report in (complete, plan, results, manifest.get("scope", {}))),
        "condition_count_matches": all(integer_equals(report.get("condition_count"), 4) for report in (complete, results))
            and len(results.get("conditions", [])) == 4,
        "prespecified_conditions_match": plan.get("fixed_before_sampling") is True
            and plan.get("conditions") == expected_conditions
            and [{key: condition.get(key) for key in condition_keys} for condition in results.get("conditions", [])] == expected_conditions,
        "sample_count_matches": len(samples) == 12
            and all(integer_equals(report.get("sample_count"), 12) for report in (complete, results)),
        "manifest_matches_results": samples == results.get("samples"),
        "reference_recipe_matches": all(integer_equals(report.get("reference_rows"), 4096)
            and integer_equals(report.get("reference_seed"), 13026) and integer_equals(report.get("sample_batch"), 64)
            for report in (plan, replay))
            and integer_equals(plan.get("sample_rows"), 512) and integer_equals(plan.get("sampling_steps"), 50)
            and integer_equals(plan.get("public_smoke_seed"), 14026),
        "age_reference_retains_all_rows_and_tails": integer_equals(reference.get("age_reference_rows"), 4096)
            and reference.get("age_reference_tails_retained") is True
            and valid_digest(reference.get("age_reference_array_sha256"))
            and reference.get("age_reference_array_sha256") == results.get("age_reference_array_sha256"),
        "generation_seed_plan_matches": all(report.get("generation_seeds") == list(comparison.GENERATION_SEEDS.values())
            for report in (plan, results)),
        "inputs_and_model_unchanged": all(report.get("inputs_unchanged") is True and report.get("model_unchanged") is True
            for report in (complete, results)) and all(results.get("input_checks", {}).get(key) is True for key in
                ("verified_files_unchanged", "frozen_model_unchanged", "plain_model_tensors_unchanged")),
        "no_new_training": all(report.get("training_performed") is False and integer_equals(report.get("new_training_fits"), 0)
            for report in (complete, results)),
        "one_cached_age_release_with_explicit_new_release_count": type(new_releases) is int and new_releases in (0, 1)
            and integer_equals(complete.get("new_marginal_releases"), new_releases)
            and all(integer_equals(report.get("cached_age_target_releases_reused"), 1)
                for report in (complete, results, manifest.get("scope", {}))),
        "additional_age_epsilon_matches": all(report.get("additional_age_epsilon") == target.EPSILON_AGE
            for report in (plan, results, complete, manifest.get("scope", {}))),
        "age_method_fixed": all(report.get("age_method") == age_method.method_config()
            for report in (plan, results, manifest.get("scope", {})))
            and plan.get("age_target_config") == target.target_config(),
        "no_oracle_grouping_or_retraining": plan.get("include_train_oracle") is False
            and results.get("include_train_oracle") is False and plan.get("vocabulary_changed") is False
            and results.get("vocabulary_changed") is False and all(condition.get("grouped_features") == []
                and condition.get("guidance_resolution") == "fine" for condition in results.get("conditions", [])),
        "age_target_receipt_matches_fixed_mechanism": receipt_valid(receipt),
        "one_target_digest_reused": all(report.get("age_target_sha256") == receipt.get("target_sha256")
            for report in (results, complete, manifest.get("scope", {}))),
        "historical_runtime_identities_match": results.get("runtime", {}).get("checkpoint_sha256") == CHECKPOINT_SHA256
            and results.get("runtime", {}).get("cached_target_sha256") == TARGET_SHA256
            and results.get("runtime", {}).get("model_state_sha256") == results.get("model_sha256")
            and results.get("runtime", {}).get("oracle_authorized") is False,
        "gate_order_matches": gates.get("status") == "passed" and gates.get("stage_order") == plan.get("stage_order") == STAGE_ORDER
            and results.get("age_gates") == gates,
    }
    draws = replay.get("draws", [])
    checks["all_three_historical_B_C_and_zero_replays_pass"] = (complete.get("replay_passed") is True
        and replay.get("status") == "passed" and gates.get("historical_replay_passed") is True
        and len(draws) == 3 and {draw.get("draw_id") for draw in draws} == set(comparison.GENERATION_SEEDS)
        and all(type(draw.get("draw_id")) is int and draw.get("generation_seed") == comparison.GENERATION_SEEDS[draw["draw_id"]]
            and all(draw.get(key) is True for key in ("b_matches_historical", "zero_matches_b", "zero_rng_matches_b", "c_matches_historical"))
            for draw in draws))
    zero = gates.get("zero_age_replays", [])
    checks["all_six_zero_age_array_and_rng_replays_pass"] = (len(zero) == 3
        and {draw.get("draw_id") for draw in zero} == set(comparison.GENERATION_SEEDS)
        and all(type(draw.get("draw_id")) is int and draw.get("generation_seed") == comparison.GENERATION_SEEDS[draw["draw_id"]]
            and all(draw.get(key) is True for key in ("b_array_matches", "b_rng_matches", "c_array_matches", "c_rng_matches"))
            for draw in zero))
    smoke = gates.get("public_age_smoke", {})
    checks["active_public_smoke_before_target_passed"] = (smoke.get("passed") is True
        and smoke.get("completed_before_target") is True and smoke.get("included_in_experiment") is False
        and integer_equals(smoke.get("sample_rows"), 512) and integer_equals(smoke.get("generation_seed"), 14026)
        and smoke.get("strength") == smoke.get("categorical_strength") == 1.0
        and smoke.get("categorical_condition") == "cached_all_s100"
        and valid_digest(smoke.get("sample_array_sha256"))
        and age_audit_valid(smoke.get("audit"), active=True))
    target_gate = gates.get("age_target", {})
    checks["target_opened_after_gates_with_recorded_release_count"] = (
        target_gate.get("status") == ("created" if new_releases == 1 else "reused")
        and integer_equals(target_gate.get("new_release_count"), new_releases)
        and target_gate.get("target_sha256") == receipt.get("target_sha256")
        and target_gate.get("receipt_sha256") == sha256(generation / "age_target_receipt.json"))
    artifacts = complete.get("artifact_sha256", {})
    checks["generation_artifact_hashes_match"] = isinstance(artifacts, dict) and set(artifacts) == set(GENERATION_ARTIFACTS)
    if checks["generation_artifact_hashes_match"]:
        checks["generation_artifact_hashes_match"] = all(
            artifacts[name] == sha256(regular_file(generation / name, out)) for name in GENERATION_ARTIFACTS)
    sources = results.get("runner_source_sha256", {})
    checks["generation_source_hashes_match"] = (sources == plan.get("runner_source_sha256")
        == provenance.get("runner_source_sha256") and source_hashes_match(sources, SOURCE_NAMES))
    conditions_by_id = {condition.get("id"): condition for condition in results.get("conditions", [])}
    checks["categorical_offsets_held_exactly_fixed"] = set(conditions_by_id) == set(expected_by_id) and all(
        valid_digest(condition.get("categorical_offsets_sha256")) for condition in conditions_by_id.values())
    if checks["categorical_offsets_held_exactly_fixed"]:
        checks["categorical_offsets_held_exactly_fixed"] = all(
            conditions_by_id[baseline]["categorical_offsets_sha256"] == conditions_by_id[candidate]["categorical_offsets_sha256"]
            for _, baseline, candidate in comparison.AGE_EFFECTS)

    expected, identities, condition_draws = {}, set(), {}
    audits, target_digests, target_evaluations = [], [], []
    for entry in samples:
        require(isinstance(entry, dict), "Invalid sample entry")
        path = Path(entry["path"])
        require(path.is_absolute(), "Generated sample paths must be absolute")
        path = regular_file(path, generation)
        require(path.suffix == ".npz" and str(path) not in expected, "Duplicate or invalid generated sample file")
        condition = expected_by_id.get(entry.get("arm"))
        require(condition is not None and entry.get("condition_id") == condition["id"], "Sample outside the AGE plan")
        require(all(entry.get(key) == condition[key] for key in condition_keys if key != "id"),
                "Sample settings differ from the fixed AGE condition")
        draw = entry.get("draw_id")
        require(type(draw) is int and draw in comparison.GENERATION_SEEDS
                and integer_equals(entry.get("generation_seed"), comparison.GENERATION_SEEDS[draw]), "Incorrect generation draw/seed")
        require(entry.get("fit_id") == comparison.FIT_ID and entry.get("model_arm") == "B_private"
                and integer_equals(entry.get("n_rows"), 512) and entry.get("key") == "X_synthetic", "Incorrect saved sample contract")
        require(entry.get("reused_successful_replay") is (entry["arm"] in ("zero", "cached_all_s100")), "Incorrect baseline replay reuse")
        require(entry.get("sha256") == sha256(path) and valid_digest(entry.get("array_sha256")), "Saved sample hash missing or changed")
        require(entry.get("categorical_offsets_sha256") == conditions_by_id[entry["arm"]].get("categorical_offsets_sha256"),
                "Per-sample categorical offset identity differs")
        identity = (entry["arm"], entry["fit_id"], entry["target_id"], draw)
        require(identity not in identities, "Duplicated AGE sample identity")
        identities.add(identity)
        expected[str(path)] = entry
        condition_draws.setdefault(entry["arm"], []).append(draw)
        active = condition["age_strength"] == 1.0
        audits.append(age_audit_valid(entry.get("age_guidance_audit"), active=active))
        target_digests.append(entry.get("age_target_sha256") == (receipt.get("target_sha256") if active else None))
        target_evaluations.append(entry.get("age_target_evaluation_sha256") == receipt.get("target_sha256")
                                  and finite_number(entry.get("age_target_l1"))
                                  and 0 <= entry["age_target_l1"] <= comparison.HISTOGRAM_L1_MAX_WITH_ROUNDOFF)
    checks["three_draws_per_condition"] = set(condition_draws) == set(expected_by_id) and all(sorted(draws) == [1, 2, 3]
        for draws in condition_draws.values())
    checks["all_sample_age_audits_match"] = len(audits) == 12 and all(audits)
    checks["all_active_samples_reuse_same_age_target"] = len(target_digests) == 12 and all(target_digests)
    checks["all_twelve_age_hint_scores_use_same_target"] = len(target_evaluations) == 12 and all(target_evaluations)
    manifest_digest = sha256(manifest_path)
    checks["diagnostic_manifest_hash_matches"] = diagnostics.get("provenance", {}).get("files", {}).get("samples_manifest", {}).get("sha256") == manifest_digest
    age_manifests = permutation.get("provenance", {}).get("sample_manifests", [])
    checks["age_manifest_hash_matches"] = len(age_manifests) == 1 and age_manifests[0].get("sha256") == manifest_digest
    for label, report in (("diagnostics", diagnostics), ("age", permutation)):
        checks[f"{label}_complete_without_training_or_release"] = (report.get("status") == "complete"
            and report.get("training_performed") is False and integer_equals(report.get("new_marginal_releases"), 0))
        checks[f"{label}_analysis_seed_matches"] = integer_equals(report.get("provenance", {}).get("seed"), 20261112)
        observed = report.get("samples", [])
        checks[f"{label}_sample_hashes_and_rows_match"] = isinstance(observed, list) and len(observed) == 12 \
            and {entry.get("path"): entry.get("sha256") for entry in observed} == {path: entry["sha256"] for path, entry in expected.items()} \
            and all(integer_equals(entry.get("rows"), 512) for entry in observed)
        checks[f"{label}_sample_identities_match"] = {(entry.get("arm"), entry.get("fit_id"), entry.get("target_id"), entry.get("draw_id"))
            for entry in observed} == identities
        controls = report.get("real_real", {})
        checks[f"{label}_twenty_dependent_controls"] = integer_equals(controls.get("repeats"), 20) \
            and len(controls.get("results", [])) == 20 and integer_equals(controls.get("rows_per_side"), 512) \
            and controls.get("within_repeat_disjoint") is True and controls.get("across_repeat_independent") is False
        files = report.get("provenance", {}).get("files", {})
        checks[f"{label}_exact_input_hashes_match"] = all(files.get(name, {}).get("sha256") == digest for name, digest in INPUT_HASHES.items())
    checks["diagnostic_source_hashes_match"] = diagnostic_source_hashes_match(diagnostics, (
        "run_prototype2_diagnostics.py", "prototype2_evaluation.py", "prototype2_relationship_checks.py"))
    checks["age_source_hashes_match"] = diagnostic_source_hashes_match(permutation, (
        "run_prototype2_age_permutation.py", "prototype2_evaluation.py", "run_prototype2_diagnostics.py", "check_prototype2_rivanna_inputs.py"))
    checks["twenty_column_shuffles_per_sample"] = all(integer_equals(entry.get("metrics", {}).get("shuffle", {}).get("repeats"), 20)
        for entry in diagnostics.get("samples", []))
    checks["twenty_age_only_permutations_per_sample"] = (permutation.get("permutation_type") == "AGE_only"
        and integer_equals(permutation.get("permutation_repeats"), 20) and integer_equals(permutation.get("sample_count"), 12))
    checks["nine_exact_shared_zero_comparisons"] = common_pairs_complete(diagnostics)
    comparison_files = compared.get("provenance", {}).get("files", {})
    checks["comparison_input_report_hashes_match"] = all(
        comparison_files.get(key, {}).get("sha256") == sha256(path)
        for key, path in (("manifest", manifest_path), ("diagnostics", diagnostic_path), ("age_permutation", permutation_path)))
    comparison_sources = {item.get("path"): item.get("sha256") for key, item in comparison_files.items()
                          if key not in ("manifest", "diagnostics", "age_permutation")}
    checks["comparison_source_hashes_match"] = source_hashes_match(comparison_sources, (
        "run_prototype2_age_guidance_comparison.py", "check_prototype2_grouped_workflow.py"))
    # Rebuild only deterministic arithmetic over existing reports. This checks
    # all six pairs, copied scores, means/ranges, and directions without reading
    # any input rows, generating samples, or measuring a new private statistic.
    rebuilt = comparison.build_report(manifest, diagnostics, permutation)
    checks["six_exact_age_effects_all_metrics_and_summaries_match"] = all(
        compared.get(key) == value for key, value in rebuilt.items() if key != "checks") \
        and all(compared.get("checks", {}).get(key) is True for key in rebuilt["checks"]) \
        and compared.get("checks", {}).get("source_reports_unchanged") is True
    failed = [name for name, passed in checks.items() if passed is not True]
    require(not failed, "AGE workflow completion checks failed: " + ", ".join(failed))
    return {
        "status": "complete", "mode": "age_guidance", "condition_count": 4, "sample_count": 12,
        "training_performed": False, "new_training_fits": 0, "new_marginal_releases": new_releases,
        "cached_age_target_releases_reused": 1, "additional_age_epsilon": target.EPSILON_AGE,
        "age_guidance": True, "include_train_oracle": False, "age_target_sha256": receipt["target_sha256"],
        "checks": checks, "generated_manifest_sha256": manifest_digest,
        "scope": "Separate frozen-B AGE pilot with historical detailed categorical C. One cached unconditional AGE histogram uses an additional epsilon=1/6; it is reused across both active arms and three draws. Exact-reference diagnostics are nonprivate local research. This is not a matched-total-budget comparison or an end-to-end DP release.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        summary = check_workflow(args.out)
        with (args.out / "completion_summary.json").open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print("Verified 4 conditions, 12 samples, historical and zero-AGE replay gates, public AGE smoke, one target receipt, six AGE effects, and both analyses.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"AGE workflow completion stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
