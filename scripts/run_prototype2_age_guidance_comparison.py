#!/usr/bin/env python3
"""Compare AGE guidance using the two existing saved-sample analysis reports.

This combines already computed metrics. It reads no real or synthetic row
arrays, samples no model, and measures no additional private statistic.
Exact-reference diagnostics remain nonprivate local research.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

from check_prototype2_grouped_workflow import read_json, require, sha256, valid_digest


FIT_ID = "gpu22692665_B_private"
HISTOGRAM_L1_MAX_WITH_ROUNDOFF = 2.0 + 2e-12
GENERATION_SEEDS = {1: 12026, 2: 12126, 3: 12226}
FEATURES = ("AGE", "SEX", "RACE", "HISPAN", "EDUCD", "OCC", "IND")
AGE_EFFECTS = (
    ("age_without_categorical_guidance", "zero", "age_only_s100"),
    ("age_with_categorical_guidance", "cached_all_s100", "cached_all_s100_age_s100"),
)
CONDITIONS = (
    {"id": "zero", "categorical_strength": 0.0, "age_strength": 0.0,
     "categorical_target_id": None, "age_target_id": None, "target_id": None},
    {"id": "cached_all_s100", "categorical_strength": 1.0, "age_strength": 0.0,
     "categorical_target_id": "cached_target01", "age_target_id": None, "target_id": "cached_target01"},
    {"id": "age_only_s100", "categorical_strength": 0.0, "age_strength": 1.0,
     "categorical_target_id": None, "age_target_id": "cached_age_target01", "target_id": "cached_age_target01"},
    {"id": "cached_all_s100_age_s100", "categorical_strength": 1.0, "age_strength": 1.0,
     "categorical_target_id": "cached_target01", "age_target_id": "cached_age_target01",
     "target_id": "cached_target01+cached_age_target01"},
)
THREE_WAY = ("AGE x SEX x EDUCD", "AGE x EDUCD x OCC", "AGE x OCC x IND")
AGE_METRICS = tuple(f"two_way/AGE x {feature}" for feature in FEATURES[1:]) + tuple(
    f"three_way/{query}" for query in THREE_WAY) + ("marginal/age_two_way", "marginal/fixed_three_way")
PERMUTATION_FIELDS = ("original", "age_permuted_mean", "age_permuted_minus_original")
MARGINAL_SUMMARIES = {
    "all_one_way": "mean_one_way_l1", "all_two_way": "mean_two_way_l1",
    "categorical_one_way": "categorical_one_way", "age_one_way": "age_one_way",
    "categorical_two_way": "categorical_two_way", "age_two_way": "age_two_way",
    "fixed_three_way": "mean_three_way_l1",
}
RELATIONSHIP_SUMMARIES = (
    "mean_interaction_residual_l1", "mean_conditional_tv", "mean_context_coverage",
    "mean_missing_context_mass", "mean_context_marginal_tv",
)
INTERACTION_QUERIES = ("SEX x EDUCD", "SEX x OCC", "EDUCD x OCC", "OCC x IND", "RACE x HISPAN")
INTERACTION_FIELDS = ("residual_l1", "reference_residual_l1", "synthetic_residual_l1",
                      "independence_baseline_residual_l1", "joint_l1")
CONDITIONAL_QUERIES = ("SEX -> EDUCD", "SEX -> OCC", "RACE -> EDUCD")
CONDITIONAL_FIELDS = ("weighted_tv", "reference_weighted_context_coverage", "missing_reference_context_mass",
                      "context_marginal_tv", "synthetic_mass_in_reference_absent_contexts")


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def common_metrics(report):
    """Copy the common evaluator's complete fixed scalar set without new data access."""
    marginals, relationships = report["marginals"], report["relationships"]
    expected_queries = {
        "one_way": set(FEATURES),
        "two_way": {" x ".join(pair) for pair in itertools.combinations(FEATURES, 2)},
        "three_way": set(THREE_WAY),
    }
    for order, queries in expected_queries.items():
        require(set(marginals[order]) == queries, "Common marginal query set changed")
    require(set(relationships["aggregate"]) == set(RELATIONSHIP_SUMMARIES)
            and set(relationships["interaction"]) == set(INTERACTION_QUERIES)
            and set(relationships["conditional"]) == set(CONDITIONAL_QUERIES),
            "Common relationship query set changed")
    flat = {f"marginal/{name}": marginals[key] for name, key in MARGINAL_SUMMARIES.items()}
    flat["marginal/age_outside_fraction"] = report["age"]["decoded_outside_0_100_fraction"]
    flat["marginal/age_outside_cohort_fraction"] = report["age"]["decoded_outside_18_65_fraction"]
    for order in expected_queries:
        flat.update({f"{order}/{query}": value for query, value in marginals[order].items()})
    flat.update({f"relationship/{key}": value for key, value in relationships["aggregate"].items()})
    for family, fields in (("interaction", INTERACTION_FIELDS), ("conditional", CONDITIONAL_FIELDS)):
        for query, metrics in relationships[family].items():
            flat.update({f"{family}/{query}/{name}": metrics[name] for name in fields})
    require(all(finite_number(value) for value in flat.values()), "Nonfinite or nonnumeric saved common metric")
    return flat


def metric_definition(name):
    if name == "age_target_l1":
        return {"direction": "lower", "definition": "normalized histogram L1 to the retained AGE hint, using its fixed bands and both tail bins",
                "equation": "sum_b |p_sample(b) - q_cached_AGE(b)|",
                "note": "Target boundary 66 differs from historical holdout boundary 65. Strict generated AGE outside 0–100 is reported separately."}
    if name.startswith("age_permutation/"):
        return {"direction": "higher" if name.endswith("/age_permuted_minus_original") else "lower",
                "definition": ("mean AGE-permuted L1 minus original L1; positive favors the original alignment"
                               if name.endswith("/age_permuted_minus_original") else "saved normalized histogram L1"),
                "equation": ("mean_r L1(permuted_AGE_r, reference) - L1(original, reference)"
                             if name.endswith("/age_permuted_minus_original") else "sum_c |p_sample(c) - p_reference(c)|")}
    if "context_coverage" in name:
        return {"direction": "higher", "definition": "reference-weighted coverage of conditioning contexts"}
    if any(name.endswith("/" + suffix) for suffix in (
            "reference_residual_l1", "synthetic_residual_l1", "independence_baseline_residual_l1")):
        return {"direction": "descriptive", "definition": "saved residual magnitude or reference baseline; not a standalone fidelity error"}
    return {"direction": "lower", "definition": "unchanged scalar error or out-of-support fraction from the common evaluator"}


def summary(values):
    require(len(values) == 3 and all(finite_number(value) for value in values),
            "Each descriptive summary must contain three finite matched draws")
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values)}


def pair_samples(samples):
    lookup = {(sample["arm"], sample["draw_id"]): sample for sample in samples}
    require(len(samples) == 12 and len(lookup) == 12
            and set(lookup) == {(condition["id"], draw) for condition in CONDITIONS for draw in GENERATION_SEEDS},
            "AGE comparison requires the full four-condition, three-draw grid")
    pairs = []
    for effect, baseline_arm, candidate_arm in AGE_EFFECTS:
        for draw in GENERATION_SEEDS:
            baseline, candidate = lookup[baseline_arm, draw], lookup[candidate_arm, draw]
            for key in ("fit_id", "draw_id", "generation_seed", "rows", "reference_rows", "categorical_strength",
                        "categorical_target_id", "permutation_seed"):
                require(type(baseline[key]) is type(candidate[key]) and baseline[key] == candidate[key],
                        f"AGE effect pair differs in {key}")
            require(baseline["age_strength"] == 0.0 and candidate["age_strength"] == 1.0
                    and baseline["age_target_id"] is None and candidate["age_target_id"] == "cached_age_target01",
                    "AGE effect must change only the planned AGE guidance factor")
            require(set(baseline["metrics"]) == set(candidate["metrics"]), "AGE effect metrics differ")
            pairs.append({
                "effect": effect, "baseline_record_id": baseline["record_id"],
                "candidate_record_id": candidate["record_id"], "baseline_arm": baseline_arm,
                "candidate_arm": candidate_arm, "baseline_target_id": baseline["target_id"],
                "candidate_target_id": candidate["target_id"],
                **{key: candidate[key] for key in ("fit_id", "draw_id", "generation_seed", "rows", "reference_rows",
                                                   "categorical_strength", "categorical_target_id", "permutation_seed")},
                "metrics": {name: {"baseline": value, "candidate": candidate["metrics"][name],
                                   "candidate_minus_baseline": candidate["metrics"][name] - value}
                            for name, value in baseline["metrics"].items()},
            })
    return pairs


def build_report(manifest, common, age):
    require(manifest.get("scope", {}).get("mode") == "age_guidance", "Manifest must explicitly declare the AGE study")
    expected = {condition["id"]: condition for condition in CONDITIONS}
    entries = manifest.get("samples", [])
    require(len(entries) == 12 and len(common.get("samples", [])) == len(age.get("samples", [])) == 12,
            "AGE study requires exactly twelve samples in all reports")
    require(common.get("status") == age.get("status") == "complete"
            and common.get("training_performed") is age.get("training_performed") is False
            and common.get("new_marginal_releases") == age.get("new_marginal_releases") == 0,
            "Downstream reports must be complete with no training or release")
    require(age.get("permutation_type") == "AGE_only" and age.get("permutation_repeats") == 20,
            "Require twenty AGE-only permutations per sample")
    require(common.get("provenance", {}).get("seed") == age.get("provenance", {}).get("seed") == 20261112,
            "Analysis seeds differ from the fixed plan")
    for key in ("data_npz", "schema"):
        left = common["provenance"]["files"][key]["sha256"]
        right = age["provenance"]["files"][key]["sha256"]
        require(valid_digest(left) and left == right, "Existing analyses use different inputs")
    common_by_id = {sample["record_id"]: sample for sample in common["samples"]}
    age_by_id = {sample["record_id"]: sample for sample in age["samples"]}
    require(len(common_by_id) == len(age_by_id) == 12 and set(common_by_id) == set(age_by_id),
            "Analysis sample record identities differ")
    samples, identities, paths = [], set(), set()
    for index, entry in enumerate(entries):
        condition = expected.get(entry.get("arm"))
        require(condition is not None and entry.get("condition_id") == condition["id"], "Unplanned AGE condition")
        for key in ("categorical_strength", "age_strength", "categorical_target_id", "age_target_id", "target_id"):
            require(entry.get(key) == condition[key], f"AGE condition {key} differs")
        draw = entry.get("draw_id")
        require(type(draw) is int and draw in GENERATION_SEEDS
                and type(entry.get("generation_seed")) is int
                and entry["generation_seed"] == GENERATION_SEEDS[draw]
                and entry.get("fit_id") == FIT_ID and entry.get("model_arm") == "B_private"
                and type(entry.get("n_rows")) is int and entry["n_rows"] == 512,
                "AGE sample differs from the fixed fit/draw/row plan")
        require(valid_digest(entry.get("sha256")) and valid_digest(entry.get("array_sha256")),
                "Missing generated sample identity hashes")
        require(finite_number(entry.get("age_target_l1")) and 0 <= entry["age_target_l1"] <= HISTOGRAM_L1_MAX_WITH_ROUNDOFF
                and valid_digest(manifest["scope"].get("age_target_sha256"))
                and entry.get("age_target_evaluation_sha256") == manifest["scope"]["age_target_sha256"],
                "AGE hint-fit score requires the same retained target and a finite L1 in [0,2]")
        identity = (entry["arm"], draw)
        require(identity not in identities and entry["path"] not in paths, "Duplicated AGE sample")
        identities.add(identity)
        paths.add(entry["path"])
        record_id = f"sample_{index:04d}"
        left, right = common_by_id[record_id], age_by_id[record_id]
        for key in ("arm", "fit_id", "target_id", "draw_id", "path", "sha256"):
            require(left.get(key) == right.get(key) == entry[key], "Saved analysis differs from generation manifest")
        require(type(left.get("rows")) is int and left["rows"] == right.get("rows") == 512
                and right.get("reference_rows") == 512
                and left["metrics"]["relationships"].get("n_synthetic") == 512
                and left["metrics"]["relationships"].get("n_reference") == 512,
                "AGE study requires full 512-row generated and held-out tables")
        require(right.get("checks", {}).get("completed_permutations") == 20
                and all(right["checks"].get(key) is True for key in (
                    "categorical_rows_exactly_unchanged", "AGE_values_histogram_and_support_unchanged", "sample_input_not_modified")),
                "AGE-only permutation validation failed")
        require(set(right.get("metrics", {})) == set(AGE_METRICS), "AGE permutation query set changed")
        flat = common_metrics(left["metrics"])
        metrics = {f"common/{name}": value for name, value in flat.items()}
        metrics["age_target_l1"] = entry["age_target_l1"]
        for name in AGE_METRICS:
            original = right["metrics"][name]["original"]
            require(original == flat[name], "Common and AGE-permutation original metrics differ")
            for field in PERMUTATION_FIELDS:
                value = right["metrics"][name][field]
                require(finite_number(value), "Nonfinite saved AGE-permutation metric")
                metrics[f"age_permutation/{name}/{field}"] = value
        samples.append({
            "record_id": record_id, **{key: entry[key] for key in (
                "arm", "condition_id", "fit_id", "target_id", "draw_id", "generation_seed", "path", "sha256",
                "array_sha256", "categorical_strength", "age_strength", "categorical_target_id", "age_target_id")},
            "age_target_evaluation_sha256": entry["age_target_evaluation_sha256"],
            "rows": 512, "reference_rows": 512, "permutation_seed": right["permutation_seed"], "metrics": metrics,
        })
    pairs = pair_samples(samples)
    names = tuple(samples[0]["metrics"])
    require(all(set(sample["metrics"]) == set(names) for sample in samples), "Condition metric sets differ")
    return {
        "format_version": 1, "status": "complete", "mode": "age_guidance", "nonprivate_research": True,
        "training_performed": False, "new_training_fits": 0, "new_marginal_releases": 0,
        "new_data_measurement_performed": False, "condition_count": 4, "sample_count": 12,
        "conditions": list(CONDITIONS), "metric_count": len(names),
        "metric_definitions": {name: metric_definition(name) for name in names},
        "reference": {"source": "full X_test", "rows": 512, "same_reference_for_all_conditions": True},
        "scope": {"independent_training_fits": 1, "generation_draws_per_condition": 3,
                  "cached_categorical_target_releases_reused": 1, "cached_age_target_releases_reused": 1,
                  "between_fit_standard_deviation": None, "confidence_intervals_computed": False,
                  "conditional_age_target_measured": False,
                  "evaluation": "Reuse the two existing reports; no additional data measurement"},
        "samples": samples, "matched_comparisons": pairs, "comparison_count": 6,
        "condition_summary": {condition["id"]: {
            "draw_count": 3, "independent_training_fits": 1,
            "metrics": {name: summary([sample["metrics"][name] for sample in samples
                                       if sample["arm"] == condition["id"]]) for name in names}}
            for condition in CONDITIONS},
        "effect_summary": {effect: {
            "baseline_arm": baseline, "candidate_arm": candidate, "matched_draws": 3,
            "metrics": {name: summary([pair["metrics"][name]["candidate_minus_baseline"]
                                       for pair in pairs if pair["effect"] == effect]) for name in names}}
            for effect, baseline, candidate in AGE_EFFECTS},
        "checks": {"full_grid_verified": True, "existing_analysis_identities_match": True,
                   "six_exact_age_effect_pairs": True, "common_and_age_original_metrics_match": True,
                   "all_planned_metrics_retained": True},
        "interpretation": [
            "AGE-only minus zero isolates AGE guidance without categorical guidance; combined minus categorical isolates its additional effect with the original detailed categorical hints.",
            "Candidate minus baseline is negative for a smaller error; a larger AGE permutation advantage or context coverage has the opposite preferred direction.",
            "AGE permutation advantage is mean permuted joint L1 minus original joint L1. Positive values favor the original alignment; this is not a significance test or proof of learned dependence.",
            "Every condition uses one frozen B fit, three matched generation draws, and the same retained targets. Means and draw ranges describe this one fit; no confidence interval or between-fit SD is available.",
            "Target bins use the public boundary 66 while evaluation retains its historical boundary 65 and both tail bins. These are distinct fixed definitions, not a tuning decision.",
            "AGE hint-fit L1 uses the same retained target for all four conditions, including AGE-off controls. It measures agreement with that hint, not fidelity to the held-out people. Both underflow and overflow bins are retained; the strict outside-0–100 fraction remains separate.",
            "Generated AGE is not rounded, clipped, or filtered. Existing bounded-AGE diagnostic copies are not the generated samples and are not used in these comparisons.",
            "The AGE histogram is unconditional. Changes in AGE relationships remain empirical observations, and downstream metrics are nonprivate local research.",
        ],
    }


def write_csvs(out, report):
    ids = ("record_id", "arm", "fit_id", "target_id", "draw_id", "generation_seed", "categorical_strength", "age_strength")
    with (out / "metrics_per_draw.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*ids, "metric", "value"])
        writer.writeheader()
        for sample in report["samples"]:
            for metric, value in sample["metrics"].items():
                writer.writerow({**{key: sample[key] for key in ids}, "metric": metric, "value": value})
    pair_ids = ("effect", "baseline_arm", "candidate_arm", "fit_id", "draw_id", "generation_seed", "categorical_strength")
    with (out / "matched_changes.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*pair_ids, "metric", "baseline", "candidate", "candidate_minus_baseline"])
        writer.writeheader()
        for pair in report["matched_comparisons"]:
            for metric, values in pair["metrics"].items():
                writer.writerow({**{key: pair[key] for key in pair_ids}, "metric": metric, **values})
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["summary_type", "condition_or_effect", "metric", "draws", "mean", "min", "max"])
        writer.writeheader()
        for kind in ("condition", "effect"):
            for name, item in report[kind + "_summary"].items():
                for metric, values in item["metrics"].items():
                    writer.writerow({"summary_type": kind, "condition_or_effect": name,
                                     "metric": metric, "draws": 3, **values})


def run(args):
    files = {"manifest": args.samples_manifest, "diagnostics": args.diagnostics,
             "age_permutation": args.age_permutation, "runner": Path(__file__),
             "file_helpers": Path(__file__).with_name("check_prototype2_grouped_workflow.py")}
    provenance = {"files": {name: {"path": str(Path(path).resolve(strict=True)), "sha256": sha256(path)}
                            for name, path in files.items()},
                  "seed": 20261112, "utc_started": datetime.now(timezone.utc).isoformat()}
    manifest, common, age = (read_json(files[name]) for name in ("manifest", "diagnostics", "age_permutation"))
    manifest_digest = provenance["files"]["manifest"]["sha256"]
    require(common.get("provenance", {}).get("files", {}).get("samples_manifest", {}).get("sha256") == manifest_digest,
            "Common report used another manifest")
    age_manifests = age.get("provenance", {}).get("sample_manifests", [])
    require(len(age_manifests) == 1 and age_manifests[0].get("sha256") == manifest_digest,
            "AGE report used another manifest")
    report = build_report(manifest, common, age)
    report["provenance"] = provenance
    require(all(sha256(item["path"]) == item["sha256"] for item in provenance["files"].values()),
            "An existing report changed while comparing")
    report["checks"]["source_reports_unchanged"] = True
    args.out.mkdir(parents=True, exist_ok=False)
    write_csvs(args.out, report)
    with (args.out / "age_guidance_comparison.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with (args.out / "README.txt").open("x", encoding="utf-8") as handle:
        handle.write(
            "AGE GUIDANCE EFFECTS — NONPRIVATE LOCAL RESEARCH\n\n"
            "Four conditions, three matched generation draws each, one frozen B fit.\n"
            "AGE-only minus zero measures AGE guidance without categorical guidance.\n"
            "Combined minus categorical measures the added AGE effect with the original fine categorical hints.\n"
            "L1 = sum_c |p_sample(c) - p_reference(c)|, range 0–2; lower is better.\n"
            "AGE permutation advantage = mean permuted joint L1 - original joint L1; positive favors original alignment.\n"
            "Candidate-minus-baseline differences require each metric's stated direction. Coverage and permutation advantage favor larger values.\n"
            "metrics_per_draw.csv retains every common scalar metric and the original/mean/advantage AGE-permutation metrics.\n"
            "age_target_l1 adds the saved distance to the same retained AGE hint for all four conditions. Hint fit and held-out fidelity are separate outcomes with fixed boundaries 66 and 65 respectively; both retain tail bins, and strict outside-0–100 fractions remain separate.\n"
            "matched_changes.csv contains exactly six AGE-effect comparisons with matching fit, draw, generation seed, categorical setting, and permutation stream.\n"
            "summary.csv contains four condition summaries and two AGE-effect summaries: means and min/max across three draws.\n"
            "These are generation ranges for one fit, not independent training repeats, confidence intervals, or evidence of statistical significance.\n"
            "This step only combines existing reports. No real records, sample arrays, or target probabilities are read, and no additional data statistic or private target is measured.\n"
            "Generated ages remain unrounded, unclipped, and unfiltered. Evaluation retains historical bins and tails.\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("samples-manifest", "diagnostics", "age-permutation", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args)
        print(f"Compared {report['sample_count']} saved samples, six AGE-effect pairs and {report['metric_count']} retained metrics: {args.out}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"AGE comparison stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
