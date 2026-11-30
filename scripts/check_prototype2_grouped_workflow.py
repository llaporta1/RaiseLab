#!/usr/bin/env python3
"""Check the fixed five-condition grouped workflow before packaging reports.

This is a completion gate, not a way to run or repair an experiment. It checks
the generated files, identities, exact paired contrasts, and source hashes.
It does not load the checkpoint or import numerical libraries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from prototype2_gpu_replay_backend import DATA_SHA256, SCHEMA_SHA256, CHECKPOINT_SHA256, TARGET_SHA256
from prototype2_grouped_guidance import GROUPING_ID, GROUPING_SHA256, build_conditions, mode_for_scope


INPUT_HASHES = {"data_npz": DATA_SHA256, "schema": SCHEMA_SHA256}
EXPECTED_SEEDS = {1: 12026, 2: 12126, 3: 12226}
GENERATION_ARTIFACTS = (
    "preflight.json", "plan.json", "replay.json", "reference.json", "results.json",
    "summary.txt", "sample_manifest.json", "grouping.json", "grouping_validation.json",
)
GROUPING = {
    "mapping_id": GROUPING_ID, "mapping_sha256": GROUPING_SHA256,
    "columns": {"OCC": {"fine_category_count": 531, "group_count": 8},
                "IND": {"fine_category_count": 266, "group_count": 16}},
}
FIT_ID = "gpu22692665_B_private"
REPO_ROOT = Path(__file__).resolve().parents[1]
GROUPED_QUERIES = (("OCC", (5,)), ("IND", (6,)), ("OCC x IND", (5, 6)),
                   ("AGE x OCC", (0, 5)), ("AGE x IND", (0, 6)), ("AGE x OCC x IND", (0, 5, 6)))
GROUPED_METRICS = {f"{resolution}/{query}" for resolution in ("fine", "coarse")
                   for query, _ in GROUPED_QUERIES}
CATEGORICAL_FEATURES = ("SEX", "RACE", "HISPAN", "EDUCD", "OCC", "IND")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular_file(path, root=None):
    path = Path(path)
    require(not path.is_symlink(), f"Symlink is not a regular report file: {path}")
    resolved = path.resolve(strict=True)
    if root is not None:
        resolved.relative_to(root)
    require(resolved.is_file(), f"Missing regular file: {path}")
    return resolved


def sha256(path):
    digest = hashlib.sha256()
    with regular_file(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path, root=None):
    with regular_file(path, root).open(encoding="utf-8") as handle:
        value = json.load(handle)
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def integer_equals(value, expected):
    return type(value) is int and value == expected


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def source_hashes_match(mapping, required_names):
    if not isinstance(mapping, dict) or not mapping:
        return False
    observed = set()
    for raw, expected in mapping.items():
        path = regular_file(raw)
        path.relative_to(REPO_ROOT / "scripts")
        if path.suffix != ".py" or path.name in observed or sha256(path) != expected:
            return False
        observed.add(path.name)
    return set(required_names) <= observed


def diagnostic_source_hashes_match(report, required_names):
    files = report.get("provenance", {}).get("files", {})
    sources = {entry.get("path"): entry.get("sha256")
               for key, entry in files.items()
               if key not in {"data_npz", "schema", "samples_manifest", "manifest", "grouping"}}
    return source_hashes_match(sources, required_names)


def common_pairs_complete(report):
    records = report.get("samples", [])
    pairs = report.get("matched_comparisons", [])
    if not isinstance(pairs, list) or len(pairs) != 12 or report.get("unmatched_comparisons") != []:
        return False
    lookup = {record.get("record_id"): record for record in records}
    if len(lookup) != 15 or any(not isinstance(key, str) or not key for key in lookup):
        return False
    zero = {record["draw_id"]: record for record in records if record["arm"] == "zero"}
    if set(zero) != set(EXPECTED_SEEDS):
        return False
    expected = {(zero[record["draw_id"]]["record_id"], record["record_id"])
                for record in records if record["arm"] != "zero"}
    seen = set()
    for pair in pairs:
        key = (pair.get("baseline_record_id"), pair.get("candidate_record_id"))
        if key not in expected or key in seen:
            return False
        seen.add(key)
        baseline, candidate = lookup[key[0]], lookup[key[1]]
        if (pair.get("baseline_arm") != "zero" or pair.get("candidate_arm") != candidate["arm"]
                or pair.get("comparison_scope") != "cached_target_guidance"
                or pair.get("candidate_identifiers") != {field: candidate[field]
                    for field in ("fit_id", "target_id", "draw_id")}
                or pair.get("candidate_target_id") != "cached_target01"
                or pair.get("baseline_declared_target_id") is not None
                or baseline["fit_id"] != candidate["fit_id"]
                or baseline["draw_id"] != candidate["draw_id"]
                or baseline["rows"] != candidate["rows"]
                or not integer_equals(pair.get("control_comparison_count"), 4)
                or pair.get("shared_control") is not True):
            return False
        queries = pair.get("queries", [])
        if len(queries) != 2 or {item.get("query") for item in queries} != {"RACE x HISPAN", "OCC x IND"}:
            return False
    return seen == expected


def grouped_pairs_complete(report, grouping_scope="occ_ind"):
    """Verify the six direct comparisons, plus the twelve shared-zero contrasts."""
    records = report.get("samples", [])
    pairs = report.get("matched_comparisons", [])
    if (not isinstance(pairs, list) or len(pairs) != 18
            or report.get("comparison_counts") != {"grouped_minus_fine": 6, "guided_minus_zero": 12}):
        return False
    lookup = {record.get("record_id"): record for record in records}
    identities = {(record.get("arm"), record.get("draw_id")): record for record in records}
    if len(lookup) != 15 or len(identities) != 15 or any(not isinstance(key, str) or not key for key in lookup):
        return False
    conditions = build_conditions(grouping_scope)
    if set(identities) != {(condition["id"], draw) for condition in conditions for draw in EXPECTED_SEEDS}:
        return False
    prefix = "cached_grouped_ind_all_" if grouping_scope == "ind_only" else "cached_grouped_occ_ind_all_"
    expected = set()
    for record in records:
        if record["arm"] != "zero":
            expected.add(("guided_minus_zero", identities["zero", record["draw_id"]]["record_id"], record["record_id"]))
        if record["arm"].startswith(prefix):
            fine = record["arm"].replace(prefix, "cached_all_")
            expected.add(("grouped_minus_fine", identities[fine, record["draw_id"]]["record_id"], record["record_id"]))
    seen = set()
    for pair in pairs:
        key = (pair.get("comparison_type"), pair.get("baseline_record_id"), pair.get("candidate_record_id"))
        if key not in expected or key in seen:
            return False
        seen.add(key)
        baseline, candidate = lookup[key[1]], lookup[key[2]]
        if (pair.get("baseline_arm") != baseline["arm"] or pair.get("candidate_arm") != candidate["arm"]
                or baseline["fit_id"] != candidate["fit_id"]
                or baseline["draw_id"] != candidate["draw_id"]
                or baseline["generation_seed"] != candidate["generation_seed"]
                or baseline["rows"] != candidate["rows"]
                or not integer_equals(baseline.get("reference_rows"), 512)
                or not integer_equals(candidate.get("reference_rows"), 512)
                or (key[0] == "grouped_minus_fine" and baseline.get("strength") != candidate.get("strength"))):
            return False
        for field in ("fit_id", "draw_id", "generation_seed", "rows", "reference_rows", "strength"):
            if pair.get(field) != candidate[field]:
                return False
        if (pair.get("baseline_target_id") != baseline["target_id"]
                or pair.get("candidate_target_id") != candidate["target_id"]):
            return False
        metrics = pair.get("metrics", {})
        if set(metrics) != GROUPED_METRICS:
            return False
        for name, metric in metrics.items():
            left, right = baseline.get("metrics", {}).get(name), candidate.get("metrics", {}).get(name)
            if (type(left) not in (int, float) or type(right) not in (int, float)
                    or not math.isfinite(left) or not math.isfinite(right)
                    or not 0 <= left <= 2 or not 0 <= right <= 2
                    or metric.get("baseline") != left or metric.get("candidate") != right
                    or type(metric.get("candidate_minus_baseline")) not in (int, float)
                    or not math.isclose(metric["candidate_minus_baseline"], right - left, rel_tol=0, abs_tol=1e-12)):
                return False
    return seen == expected


def non_ind_offsets_match(conditions):
    """Require recorded byte identities for all unchanged categorical offsets."""
    if not isinstance(conditions, list) or len(conditions) != 5:
        return False
    expected = {condition["id"] for condition in build_conditions("ind_only")}
    if any(not isinstance(condition, dict) for condition in conditions):
        return False
    by_id = {condition.get("id"): condition for condition in conditions}
    if set(by_id) != expected:
        return False
    for condition in conditions:
        hashes = condition.get("offsets_sha256_by_feature")
        if (not isinstance(hashes, dict) or set(hashes) != set(CATEGORICAL_FEATURES)
                or not all(valid_digest(value) for value in hashes.values())):
            return False
    return all(
        by_id[f"cached_grouped_ind_all_s{suffix}"]["offsets_sha256_by_feature"][feature]
        == by_id[f"cached_all_s{suffix}"]["offsets_sha256_by_feature"][feature]
        for suffix in ("050", "100") for feature in CATEGORICAL_FEATURES if feature != "IND")


def check_workflow(out, grouping_scope="occ_ind"):
    expected_mode = mode_for_scope(grouping_scope)
    out = Path(out).resolve(strict=True)
    generation = out / "generation"
    complete = read_json(generation / "COMPLETED.json", out)
    plan = read_json(generation / "plan.json", out)
    replay = read_json(generation / "replay.json", out)
    results = read_json(generation / "results.json", out)
    manifest_path = generation / "sample_manifest.json"
    manifest = read_json(manifest_path, out)
    audit = read_json(generation / "grouping_validation.json", out)
    diagnostics = read_json(out / "diagnostics/diagnostics.json", out)
    age = read_json(out / "age_permutation/age_permutation.json", out)
    grouped = read_json(out / "grouped_diagnostics/grouped_diagnostics.json", out)
    expected_plan = build_conditions(grouping_scope)
    expected_by_id = {item["id"]: item for item in expected_plan}
    samples = manifest.get("samples", [])
    require(isinstance(samples, list), "Manifest samples must be a list")
    condition_keys = tuple(expected_plan[0])
    checks = {
        "generation_complete": complete.get("status") == results.get("status") == "complete",
        "mode_matches": all(report.get("mode") == expected_mode for report in (complete, plan, results)),
        "condition_count_matches": all(integer_equals(report.get("condition_count"), 5) for report in (complete, results))
            and len(results.get("conditions", [])) == 5,
        "prespecified_conditions_match": plan.get("fixed_before_sampling") is True
            and plan.get("conditions") == expected_plan
            and [{key: item.get(key) for key in condition_keys} for item in results.get("conditions", [])] == expected_plan,
        "sample_count_matches": len(samples) == 15
            and all(integer_equals(report.get("sample_count"), 15) for report in (complete, results)),
        "manifest_matches_results": results.get("samples") == samples,
        "replay_passed": complete.get("replay_passed") is True and replay.get("status") == "passed",
        "reference_recipe_matches": all(integer_equals(report.get("reference_rows"), 4096)
            and integer_equals(report.get("reference_seed"), 13026)
            and integer_equals(report.get("sample_batch"), 64) for report in (plan, replay))
            and integer_equals(plan.get("sample_rows"), 512) and integer_equals(plan.get("sampling_steps"), 50),
        "generation_seed_plan_matches": all(report.get("generation_seeds") == list(EXPECTED_SEEDS.values()) for report in (plan, results)),
        "inputs_and_model_unchanged": complete.get("inputs_unchanged") is True
            and complete.get("model_unchanged") is True and results.get("inputs_unchanged") is True
            and results.get("model_unchanged") is True
            and all(results.get("input_checks", {}).get(key) is True for key in
                    ("verified_files_unchanged", "frozen_model_unchanged", "plain_model_tensors_unchanged")),
        "no_new_training_or_private_release": all(report.get("training_performed") is False
            and integer_equals(report.get("new_training_fits"), 0)
            and integer_equals(report.get("new_marginal_releases"), 0) for report in (complete, results)),
        "no_oracle_or_AGE_guidance": plan.get("include_train_oracle") is False
            and plan.get("age_guidance") is False and complete.get("age_guidance") is False,
        "grouping_identity_matches": all(report.get("grouping") == GROUPING for report in (plan, results, complete, grouped))
            and sha256(regular_file(generation / "grouping.json", out)) == GROUPING_SHA256,
        "grouping_schema_validation_passed": audit.get("mapping_id") == GROUPING_ID
            and audit.get("mapping_sha256") == GROUPING_SHA256 and audit.get("schema_sha256") == SCHEMA_SHA256
            and audit.get("actual_schema_file_checked") is True and audit.get("exact_ordered_schema_match") is True
            and all(audit.get("columns", {}).get(name, {}).get("exact_ordered_schema_match") is True
                and audit["columns"][name].get("one_group_per_code") is True
                and all(audit["columns"][name].get(key) == value for key, value in counts.items())
                for name, counts in GROUPING["columns"].items()),
        "historical_runtime_identities_match": results.get("runtime", {}).get("checkpoint_sha256") == CHECKPOINT_SHA256
            and results.get("runtime", {}).get("cached_target_sha256") == TARGET_SHA256
            and results.get("runtime", {}).get("model_state_sha256") == results.get("model_sha256")
            and results.get("runtime", {}).get("oracle_authorized") is False,
    }
    if grouping_scope == "ind_only":
        checks["ind_only_grouping_scope_matches"] = all(
            report.get("grouping_scope") == "ind_only" and report.get("grouped_features") == ["IND"]
            for report in (complete, plan, results, grouped, manifest.get("scope", {}),
                           results.get("scope", {}), grouped.get("scope", {}))) \
            and grouped.get("mode") == expected_mode
        checks["non_ind_offsets_exactly_match_detailed"] = non_ind_offsets_match(results.get("conditions"))
    draws = replay.get("draws", [])
    checks["all_three_B_C_and_zero_guidance_replays_pass"] = (
        len(draws) == 3 and {draw.get("draw_id") for draw in draws} == set(EXPECTED_SEEDS)
        and all(type(draw.get("draw_id")) is int
            and draw.get("generation_seed") == EXPECTED_SEEDS[draw["draw_id"]]
            and all(draw.get(key) is True for key in
                ("b_matches_historical", "zero_matches_b", "zero_rng_matches_b", "c_matches_historical")) for draw in draws))
    artifacts = complete.get("artifact_sha256", {})
    checks["generation_artifact_hashes_match"] = isinstance(artifacts, dict) and set(artifacts) == set(GENERATION_ARTIFACTS)
    if checks["generation_artifact_hashes_match"]:
        checks["generation_artifact_hashes_match"] = all(artifacts[name] == sha256(regular_file(generation / name, out))
                                                       for name in GENERATION_ARTIFACTS)
    sources = results.get("runner_source_sha256", {})
    checks["generation_source_hashes_match"] = sources == plan.get("runner_source_sha256") and source_hashes_match(sources, (
        "run_prototype2_grouped_guidance.py", "prototype2_grouped_guidance.py",
        "run_prototype2_guidance_sweep.py", "prototype2_gpu_replay_backend.py"))

    expected, identities, condition_draws = {}, set(), {}
    for entry in samples:
        require(isinstance(entry, dict), "Invalid generated sample entry")
        source = Path(entry["path"])
        require(source.is_absolute(), "Generated sample paths must be absolute")
        source = regular_file(source, generation)
        require(source.suffix == ".npz" and str(source) not in expected, "Duplicate or invalid sample path")
        require(entry.get("key") == "X_synthetic" and integer_equals(entry.get("n_rows"), 512), "Unexpected sample array contract")
        require(entry.get("fit_id") == FIT_ID and entry.get("model_arm") == "B_private", "Frozen model identity differs")
        draw = entry.get("draw_id")
        require(type(draw) is int and draw in EXPECTED_SEEDS, "Unexpected generation draw ID")
        condition = expected_by_id.get(entry.get("arm"))
        require(condition is not None and entry.get("condition_id") == condition["id"], "Sample differs from prespecified grid")
        target = None if condition["id"] == "zero" else "cached_target01"
        require(entry.get("target_id") == target and integer_equals(entry.get("generation_seed"), EXPECTED_SEEDS[draw])
                and all(entry.get(key) == condition[key] for key in
                    ("target_kind", "strength", "active_features", "guidance_resolution")), "Sample settings differ from prespecified condition")
        if grouping_scope == "ind_only":
            require(entry.get("grouping_scope") == "ind_only"
                    and entry.get("grouped_features") == (["IND"] if condition["guidance_resolution"] == "grouped_ind" else []),
                    "Sample grouping scope differs from IND-only treatment")
        require(entry.get("reused_successful_replay") is (condition["id"] in ("zero", "cached_all_s100")), "Replay sample reuse differs")
        require(valid_digest(entry.get("sha256")) and entry["sha256"] == sha256(source), "Sample byte hash differs from manifest")
        require(valid_digest(entry.get("array_sha256")), "Sample array hash is missing")
        identity = (entry["arm"], entry["fit_id"], entry["target_id"], draw)
        require(identity not in identities, "Duplicate sample identity")
        identities.add(identity)
        condition_draws.setdefault(entry["arm"], []).append(draw)
        expected[str(source)] = entry
    checks["three_draws_per_condition"] = set(condition_draws) == set(expected_by_id) and all(sorted(values) == [1, 2, 3] for values in condition_draws.values())
    manifest_digest = sha256(manifest_path)
    checks["diagnostic_manifest_hash_matches"] = diagnostics.get("provenance", {}).get("files", {}).get("samples_manifest", {}).get("sha256") == manifest_digest
    age_manifests = age.get("provenance", {}).get("sample_manifests", [])
    checks["age_manifest_hash_matches"] = len(age_manifests) == 1 and age_manifests[0].get("sha256") == manifest_digest
    checks["grouped_manifest_hash_matches"] = grouped.get("provenance", {}).get("files", {}).get("manifest", {}).get("sha256") == manifest_digest
    for label, report in (("diagnostics", diagnostics), ("age", age), ("grouped", grouped)):
        checks[f"{label}_complete"] = report.get("status") == "complete"
        checks[f"{label}_no_training_or_release"] = report.get("training_performed") is False and integer_equals(report.get("new_marginal_releases"), 0)
        checks[f"{label}_analysis_seed_matches"] = integer_equals(report.get("provenance", {}).get("seed"), 20261112)
        observed = report.get("samples", [])
        checks[f"{label}_sample_hashes_and_rows_match"] = isinstance(observed, list) and len(observed) == 15 \
            and {entry.get("path"): entry.get("sha256") for entry in observed} == {path: entry["sha256"] for path, entry in expected.items()} \
            and all(integer_equals(entry.get("rows"), 512) for entry in observed)
        checks[f"{label}_sample_identities_match"] = {(entry.get("arm"), entry.get("fit_id"), entry.get("target_id"), entry.get("draw_id")) for entry in observed} == identities
        controls = report.get("real_real", {})
        checks[f"{label}_twenty_dependent_controls"] = integer_equals(controls.get("repeats"), 20) \
            and len(controls.get("results", [])) == 20 and integer_equals(controls.get("rows_per_side"), 512) \
            and controls.get("within_repeat_disjoint") is True and controls.get("across_repeat_independent") is False
        files = report.get("provenance", {}).get("files", {})
        checks[f"{label}_exact_input_hashes_match"] = all(files.get(name, {}).get("sha256") == digest for name, digest in INPUT_HASHES.items())
    checks["diagnostic_source_hashes_match"] = diagnostic_source_hashes_match(diagnostics, (
        "run_prototype2_diagnostics.py", "prototype2_evaluation.py", "prototype2_relationship_checks.py"))
    checks["age_source_hashes_match"] = diagnostic_source_hashes_match(age, (
        "run_prototype2_age_permutation.py", "prototype2_evaluation.py", "run_prototype2_diagnostics.py", "check_prototype2_rivanna_inputs.py"))
    checks["grouped_source_hashes_match"] = diagnostic_source_hashes_match(grouped, (
        "run_prototype2_grouped_diagnostics.py", "prototype2_grouped_guidance.py", "prototype2_evaluation.py"))
    checks["age_only_twenty_permutations"] = age.get("permutation_type") == "AGE_only" \
        and integer_equals(age.get("permutation_repeats"), 20) and integer_equals(age.get("sample_count"), 15)
    checks["twenty_column_shuffles_per_sample"] = all(integer_equals(entry.get("metrics", {}).get("shuffle", {}).get("repeats"), 20) for entry in diagnostics.get("samples", []))
    checks["every_guided_draw_has_exact_zero_comparison"] = common_pairs_complete(diagnostics)
    checks["grouped_six_direct_and_twelve_zero_comparisons"] = grouped_pairs_complete(grouped, grouping_scope)
    definition = grouped.get("metric_definition", {})
    checks["grouped_query_definitions_match"] = definition.get("range") == [0, 2] \
        and definition.get("lower_is_better") is True and definition.get("resolutions") == ["fine", "coarse"] \
        and definition.get("queries") == [{"name": query, "columns": list(columns)} for query, columns in GROUPED_QUERIES] \
        and all(set(entry.get("metrics", {})) == GROUPED_METRICS for entry in grouped.get("samples", []))
    checks["grouped_common_holdout_reference"] = grouped.get("reference", {}).get("source") == "full X_test" \
        and integer_equals(grouped.get("reference", {}).get("rows"), 512) \
        and grouped.get("reference", {}).get("same_reference_for_all_conditions") is True \
        and valid_digest(grouped.get("reference", {}).get("evaluation_codes_sha256"))
    checks["grouped_sample_settings_and_array_hashes_match"] = all(
        entry.get("path") in expected and all(entry.get(key) == expected[entry["path"]].get(key) for key in
            ("condition_id", "generation_seed", "guidance_resolution", "strength", "array_sha256"))
        for entry in grouped.get("samples", []))
    if grouping_scope == "ind_only":
        checks["grouped_sample_grouping_scope_matches"] = all(
            entry.get("path") in expected and all(entry.get(key) == expected[entry["path"]].get(key)
                for key in ("grouping_scope", "grouped_features"))
            for entry in grouped.get("samples", []))
    checks["grouped_analysis_validation_passed"] = integer_equals(grouped.get("condition_count"), 5) \
        and integer_equals(grouped.get("sample_count"), 15) and grouped.get("age_guidance_performed") is False \
        and integer_equals(grouped.get("new_training_fits"), 0) and all(grouped.get("checks", {}).get(key) is True for key in (
            "full_grid_verified", "sample_hashes_match", "sample_array_hashes_match", "exact_pairing",
            "coarsening_preserves_row_counts", "coarse_l1_not_above_fine", "inputs_unchanged"))
    failed = [name for name, passed in checks.items() if passed is not True]
    require(not failed, "Grouped workflow completion checks failed: " + ", ".join(failed))
    summary = {
        "status": "complete", "mode": expected_mode, "include_train_oracle": False,
        "condition_count": 5, "sample_count": 15, "training_performed": False,
        "new_training_fits": 0, "new_marginal_releases": 0, "age_guidance": False,
        "grouping": GROUPING, "checks": checks, "generated_manifest_sha256": manifest_digest,
        "scope": "Frozen-B guidance using one retained private fit and cached target. Grouped hints are sums of the retained fine hints. Exact-reference analyses are nonprivate local research; no end-to-end DP release is claimed.",
    }
    if grouping_scope == "ind_only":
        summary.update(grouping_scope="ind_only", grouped_features=["IND"])
        summary["scope"] += " Only IND guidance is grouped; all five other categorical offsets match the detailed controls exactly at each strength. AGE guidance is absent."
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Completed workflow directory")
    parser.add_argument("--grouping-scope", choices=("occ_ind", "ind_only"), default="occ_ind")
    args = parser.parse_args(argv)
    try:
        summary = check_workflow(args.out, args.grouping_scope)
        with (args.out / "completion_summary.json").open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print("Verified 5 conditions, 15 samples, all replay gates, 6 grouped-versus-fine contrasts, and all three analyses.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Grouped workflow completion stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
