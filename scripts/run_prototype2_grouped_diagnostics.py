#!/usr/bin/env python3
"""Compare saved fine and grouped guidance on identical fine/coarse queries.

This fixed five-condition study reads saved arrays only. It applies the same
public OCC/IND map to generated and held-out rows for evaluation, preserves
AGE and the other four categorical columns, and never trains or samples a
model or measures a new private target. Exact real-reference diagnostics are
NONPRIVATE local research.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import numpy as np

import check_prototype2_rivanna_inputs as input_gate
import prototype2_evaluation as evaluation
import prototype2_grouped_guidance as grouping
import run_prototype2_diagnostics as diagnostics
import run_prototype2_guidance_sweep as sweep


FEATURES = evaluation.FEATURES
CONDITIONS = (
    ("zero", 0.0, "none"),
    ("cached_all_s050", 0.5, "fine"),
    ("cached_all_s100", 1.0, "fine"),
    ("cached_grouped_occ_ind_all_s050", 0.5, "grouped_occ_ind"),
    ("cached_grouped_occ_ind_all_s100", 1.0, "grouped_occ_ind"),
)
IND_ONLY_CONDITIONS = (
    ("zero", 0.0, "none"),
    ("cached_all_s050", 0.5, "fine"),
    ("cached_all_s100", 1.0, "fine"),
    ("cached_grouped_ind_all_s050", 0.5, "grouped_ind"),
    ("cached_grouped_ind_all_s100", 1.0, "grouped_ind"),
)
QUERY_COLUMNS = (
    ("OCC", (5,)),
    ("IND", (6,)),
    ("OCC x IND", (5, 6)),
    ("AGE x OCC", (0, 5)),
    ("AGE x IND", (0, 6)),
    ("AGE x OCC x IND", (0, 5, 6)),
)
METRIC_NAMES = tuple(f"{resolution}/{query}" for resolution in ("fine", "coarse")
                     for query, _ in QUERY_COLUMNS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def conditions_for_scope(grouping_scope="occ_ind"):
    require(grouping_scope in ("occ_ind", "ind_only"), "Unknown grouping scope")
    return CONDITIONS if grouping_scope == "occ_ind" else IND_ONLY_CONDITIONS


def coarsen_codes(codes, domains, mapping):
    """Map categorical indices through the exact public schema-index lookup."""
    checked, _, checked_domains = evaluation._code_tables(codes, codes, domains)
    require(len(checked_domains) == 7, "Expected seven evaluation-code columns")
    result = checked.copy()
    broad_domains = checked_domains.copy()
    for column, feature in ((5, "OCC"), (6, "IND")):
        description = mapping["columns"][feature]
        lookup = np.asarray(description["index_to_group"])
        count = description["group_count"]
        require(lookup.dtype.kind in "iu" and lookup.ndim == 1
                and len(lookup) == int(checked_domains[column])
                and type(count) is int and count > 0
                and np.all((lookup >= 0) & (lookup < count)),
                f"Invalid {feature} schema-index grouping")
        result[:, column] = lookup[checked[:, column]]
        broad_domains[column] = count
    require(result.shape == checked.shape and np.array_equal(result[:, :5], checked[:, :5]),
            "Grouping changed rows, AGE, or another categorical column")
    evaluation._code_tables(result, result, broad_domains)
    return result, broad_domains


def coarse_counts(codes, domains):
    """Complete small-domain counts, with every row retained in each query."""
    occ_size, ind_size = int(domains[5]), int(domains[6])
    occ = np.bincount(codes[:, 5], minlength=occ_size)
    ind = np.bincount(codes[:, 6], minlength=ind_size)
    joint = np.bincount(codes[:, 5] * ind_size + codes[:, 6],
                        minlength=occ_size * ind_size).reshape(occ_size, ind_size)
    require(int(occ.sum()) == int(ind.sum()) == int(joint.sum()) == len(codes),
            "Coarse histogram counts lost or duplicated rows")
    return {"OCC": occ.tolist(), "IND": ind.tolist(), "OCC x IND": joint.tolist()}


def compare_resolutions(sample_codes, reference_codes, domains, mapping):
    """Score a fixed query in both resolutions against the same reference rows."""
    broad, broad_domains = coarsen_codes(sample_codes, domains, mapping)
    broad_reference, reference_domains = coarsen_codes(reference_codes, domains, mapping)
    require(np.array_equal(broad_domains, reference_domains), "Coarse reference domains differ")
    metrics = {}
    for query, columns in QUERY_COLUMNS:
        fine = evaluation.marginal_l1(sample_codes, reference_codes, columns, domains)
        coarse = evaluation.marginal_l1(broad, broad_reference, columns, broad_domains)
        require(coarse <= fine + 1e-12, f"Coarsening increased histogram L1 for {query}")
        metrics[f"fine/{query}"] = fine
        metrics[f"coarse/{query}"] = coarse
    return metrics, coarse_counts(broad, broad_domains)


def load_records(path, categories, grouping_scope="occ_ind"):
    """Require the full fixed grid and authenticate saved file/array identities."""
    path = Path(path).resolve(strict=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(payload, dict) and isinstance(payload.get("samples"), list),
            "Grouped study requires an object containing the generated samples list")
    entries = payload["samples"]
    require(len(entries) == 15, "Grouped study requires exactly five conditions and three draws")
    if grouping_scope == "ind_only":
        require(payload.get("scope", {}).get("grouping_scope") == "ind_only"
                and payload["scope"].get("grouped_features") == ["IND"],
                "Manifest must explicitly declare IND-only grouping")
    records = diagnostics.load_manifest(path, categories)
    expected = {name: (strength, resolution) for name, strength, resolution in conditions_for_scope(grouping_scope)}
    seen, source_files = set(), set()
    for entry, record in zip(entries, records):
        arm = entry["arm"]
        draw = entry["draw_id"]
        require(arm in expected and entry.get("condition_id") == arm, "Unexpected grouped condition identity")
        require(type(draw) is int and draw in (1, 2, 3), "Grouped draw_id must be integer 1, 2, or 3")
        require((arm, draw) not in seen, "Repeated grouped condition/draw")
        seen.add((arm, draw))
        strength, resolution = expected[arm]
        target = None if arm == "zero" else "cached_target01"
        active = [] if arm == "zero" else FEATURES[1:]
        require(entry["fit_id"] == sweep.FIT_ID and entry["target_id"] == target
                and entry.get("model_arm") == "B_private", "Frozen fit/model/target identity differs")
        require(type(entry.get("generation_seed")) is int
                and entry["generation_seed"] == sweep.GENERATION_SEEDS[draw - 1],
                "Matched generation seed differs from the fixed draw plan")
        require(type(entry.get("strength")) in (int, float) and entry["strength"] == strength
                and entry.get("guidance_resolution") == resolution
                and entry.get("active_features") == active, "Guidance setting metadata differs from the fixed grid")
        if grouping_scope == "ind_only":
            actual_grouped = ["IND"] if resolution == "grouped_ind" else []
            require(entry.get("grouping_scope") == "ind_only"
                    and entry.get("grouped_features") == actual_grouped,
                    "Sample must explicitly preserve the IND-only treatment")
        require(type(entry.get("n_rows")) is int and entry["n_rows"] == sweep.SAMPLE_ROWS
                and record["rows"] == sweep.SAMPLE_ROWS
                and record["values"].dtype == np.dtype("float32"),
                "Grouped samples must be 512 historical-format float32 rows")
        require(entry.get("key") == "X_synthetic" and Path(record["path"]).suffix == ".npz",
                "Grouped samples must use the historical NPZ format")
        require(record["path"] not in source_files, "Grouped conditions must have separate saved sample files")
        source_files.add(record["path"])
        with np.load(record["path"], allow_pickle=False) as archive:
            require(set(archive.files) == {"X_synthetic", "categories", "features"}
                    and np.array_equal(archive["categories"], np.asarray(sweep.CATEGORIES))
                    and archive["features"].tolist() == FEATURES,
                    "Saved grouped sample schema differs")
        require(entry.get("sha256") == record["sha256"], "Saved sample hash differs from manifest")
        digest = sweep.array_hash(record["values"])
        require(entry.get("array_sha256") == digest, "Saved sample array hash differs from manifest")
        record.update({"condition_id": arm, "generation_seed": entry["generation_seed"],
                       "array_sha256": digest, "guidance_resolution": resolution,
                       "strength": strength, "model_arm": "B_private",
                       "active_features": active,
                       "manifest_declared_sample_hash_verified": True,
                       "manifest_declared_array_hash_verified": True})
        if grouping_scope == "ind_only":
            record.update(grouping_scope="ind_only", grouped_features=actual_grouped)
    require(seen == {(arm, draw) for arm in expected for draw in (1, 2, 3)},
            "Missing grouped condition/draw")
    return records


def matched_comparisons(samples, grouping_scope="occ_ind"):
    """Pair all guided outputs with zero and grouped outputs with their fine controls."""
    lookup = {}
    for sample in samples:
        key = (sample["arm"], sample["draw_id"])
        require(key not in lookup, "Ambiguous grouped comparison")
        lookup[key] = sample
    conditions = conditions_for_scope(grouping_scope)
    expected_keys = {(arm, draw) for arm, _, _ in conditions for draw in (1, 2, 3)}
    require(set(lookup) == expected_keys, "Grouped comparison grid is incomplete")
    comparisons = []
    for draw in (1, 2, 3):
        requests = [("guided_minus_zero", "zero", arm) for arm, _, _ in conditions if arm != "zero"]
        prefix = "cached_grouped_ind_all" if grouping_scope == "ind_only" else "cached_grouped_occ_ind_all"
        requests += [("grouped_minus_fine", f"cached_all_s{suffix}",
                      f"{prefix}_s{suffix}") for suffix in ("050", "100")]
        for comparison_type, baseline_arm, candidate_arm in requests:
            baseline, candidate = lookup[baseline_arm, draw], lookup[candidate_arm, draw]
            for field in ("fit_id", "draw_id", "generation_seed", "rows", "reference_rows"):
                require(type(baseline[field]) is type(candidate[field])
                        and baseline[field] == candidate[field], f"Matched comparison {field} differs")
            require(baseline["fit_id"] == sweep.FIT_ID and type(draw) is int
                    and candidate["generation_seed"] == sweep.GENERATION_SEEDS[draw - 1]
                    and candidate["rows"] == sweep.SAMPLE_ROWS,
                    "Matched comparison differs from the frozen fit/draw/row plan")
            require(candidate["target_id"] == "cached_target01"
                    and baseline["target_id"] == (None if baseline_arm == "zero" else "cached_target01"),
                    "Matched comparison uses a different cached target")
            if comparison_type == "grouped_minus_fine":
                require(baseline["strength"] == candidate["strength"],
                        "Fine and grouped comparison strengths differ")
            require(set(baseline["metrics"]) == set(candidate["metrics"]) == set(METRIC_NAMES),
                    "Matched query sets differ")
            comparisons.append({
                "comparison_type": comparison_type,
                "baseline_record_id": baseline["record_id"],
                "candidate_record_id": candidate["record_id"],
                "baseline_arm": baseline_arm, "candidate_arm": candidate_arm,
                "baseline_target_id": baseline["target_id"], "target_id": candidate["target_id"],
                "candidate_target_id": candidate["target_id"],
                "fit_id": candidate["fit_id"], "draw_id": draw,
                "generation_seed": candidate["generation_seed"], "rows": candidate["rows"],
                "reference_rows": candidate["reference_rows"], "strength": candidate["strength"],
                "metrics": {metric: {"baseline": baseline["metrics"][metric],
                                     "candidate": candidate["metrics"][metric],
                                     "candidate_minus_baseline": candidate["metrics"][metric] - baseline["metrics"][metric]}
                            for metric in METRIC_NAMES},
            })
    return comparisons


def grouping_summary(mapping):
    return {"mapping_id": grouping.GROUPING_ID, "mapping_sha256": grouping.GROUPING_SHA256,
            "columns": {name: {key: mapping["columns"][name][key]
                                for key in ("fine_category_count", "group_count")}
                        for name in ("OCC", "IND")}}


def source_provenance(args, gate):
    files = {"data_npz": args.data_npz, "schema": args.schema,
             "grouping": args.grouping, "manifest": args.samples_manifest,
             "runner": Path(__file__), "common_evaluator": Path(evaluation.__file__),
             "diagnostic_helpers": Path(diagnostics.__file__),
             "grouping_helpers": Path(grouping.__file__),
             "array_hash_helpers": Path(sweep.__file__), "input_gate": Path(input_gate.__file__)}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                           cwd=Path(__file__).resolve().parent,
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"files": {name: {"path": str(Path(path).resolve(strict=True)),
                              "sha256": diagnostics.sha256(path)} for name, path in files.items()},
            "input_preflight": gate, "git_head": revision, "python": platform.python_version(),
            "numpy": np.__version__, "seed": args.seed,
            "utc_started": datetime.now(timezone.utc).isoformat()}


def summary(values):
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values)}


def write_csvs(out, report):
    ids = ["record_id", "arm", "fit_id", "target_id", "draw_id", "generation_seed",
           "guidance_resolution", "strength", "rows", "reference_rows"]
    with (out / "metrics_per_draw.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ids + ["metric", "value"])
        writer.writeheader()
        for sample in report["samples"]:
            for metric, value in sample["metrics"].items():
                writer.writerow({**{key: sample[key] for key in ids}, "metric": metric, "value": value})
    pair_ids = ["comparison_type", "baseline_record_id", "candidate_record_id", "baseline_arm",
                "candidate_arm", "baseline_target_id", "target_id", "fit_id", "draw_id",
                "generation_seed", "rows", "reference_rows", "strength"]
    with (out / "matched_changes.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=pair_ids +
                               ["metric", "baseline", "candidate", "candidate_minus_baseline"])
        writer.writeheader()
        for comparison in report["matched_comparisons"]:
            for metric, values in comparison["metrics"].items():
                writer.writerow({**{key: comparison[key] for key in pair_ids}, "metric": metric, **values})
    with (out / "real_real_controls.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["repeat_id", "rows_per_side", "metric", "value"])
        writer.writeheader()
        for control in report["real_real"]["results"]:
            for metric, value in control["metrics"].items():
                writer.writerow({"repeat_id": control["repeat_id"], "rows_per_side": control["rows_per_side"],
                                 "metric": metric, "value": value})


def run_into(args):
    grouping_scope = getattr(args, "grouping_scope", "occ_ind")
    conditions = conditions_for_scope(grouping_scope)
    # No public-fixture option or alternate production path bypasses this gate.
    gate = input_gate.check_inputs(args.data_npz, args.schema)
    mapping, mapping_audit = grouping.load_grouping(args.grouping, args.schema)
    provenance = source_provenance(args, gate)
    require(provenance["files"]["data_npz"]["sha256"] == gate["data_npz_sha256"]
            and provenance["files"]["schema"]["sha256"] == gate["schema_sha256"]
            and provenance["files"]["grouping"]["sha256"] == grouping.GROUPING_SHA256,
            "A verified input changed before analysis")
    train, holdout, categories, schema = evaluation.load_pilot(args.data_npz, args.schema)
    require(categories.tolist() == list(sweep.CATEGORIES), "Grouped evaluation uses the original fine vocabulary")
    require(not args.real_real_repeats or len(train) >= 2 * args.sample_rows,
            "Real-real controls require two disjoint samples; no replacement fallback")
    records = load_records(args.samples_manifest, categories, grouping_scope)
    fine_domains = np.r_[len(evaluation.AGE_EDGES) + 1, categories]
    train_codes, _ = evaluation.evaluation_codes(train, categories, real_records=True)
    holdout_codes, _ = evaluation.evaluation_codes(holdout, categories, real_records=True)
    broad_holdout, broad_domains = coarsen_codes(holdout_codes, fine_domains, mapping)
    report = {
        "format_version": 1, "status": "complete",
        "mode": "grouped_ind_only" if grouping_scope == "ind_only" else "grouped_diagnostics",
        "nonprivate_research": True, "training_performed": False, "new_training_fits": 0,
        "new_marginal_releases": 0, "age_guidance_performed": False,
        "frozen_model_intervention_performed": False,
        "condition_count": 5, "sample_count": 15, "features": FEATURES,
        "grouping": grouping_summary(mapping), "grouping_validation": mapping_audit,
        "provenance": provenance,
        "metric_definition": {"name": "normalized histogram L1", "equation": "sum_c |p_sample(c) - p_reference(c)|",
                              "range": [0, 2], "lower_is_better": True,
                              "queries": [{"name": query, "columns": list(columns)} for query, columns in QUERY_COLUMNS],
                              "resolutions": ["fine", "coarse"],
                              "difference": "candidate minus baseline; negative favors candidate"},
        "age_edges": evaluation.AGE_EDGES.tolist(),
        "fine_domain_sizes": fine_domains.tolist(), "coarse_domain_sizes": broad_domains.tolist(),
        "reference": {"source": "full X_test", "rows": len(holdout),
                      "same_reference_for_all_conditions": True,
                      "evaluation_codes_sha256": sweep.array_hash(holdout_codes),
                      "coarse_counts": coarse_counts(broad_holdout, broad_domains)},
        "scope": {"independent_training_fits": 1, "generation_draws_per_condition": 3,
                  "cached_private_target_releases_reused": 1, "new_training_fits": 0,
                  "new_marginal_releases": 0, "age_guidance": False,
                  "between_fit_standard_deviation": None,
                  "evaluation": "Same saved arrays, same held-out reference, both fine and public grouped queries"},
        "samples": [], "matched_comparisons": [],
        "real_real": {"pool": "X_train only", "repeats": args.real_real_repeats,
                      "rows_per_side": args.sample_rows, "within_repeat_disjoint": True,
                      "across_repeat_independent": False, "results": []},
        "interpretation": [
            "Compare fine and grouped guidance at the same strength using the same query resolution.",
            "Coarsening alone cannot increase histogram L1. A smaller coarse score than fine score is not evidence of better guidance or a more accurate private target.",
            "Grouped offsets reuse sums of the retained cached target; this does not test a newly measured coarse DP target.",
            "Negative grouped-minus-fine error favors grouped guidance for that fixed query; positive values favor detailed guidance.",
            "All comparisons share one frozen B fit and one cached target. Three generation draws are descriptive repeats, not independent fits or target releases.",
            "Shared zero controls make guided-minus-zero comparisons dependent. Real-real repetitions are disjoint within each repeat but can overlap across repeats; they are not an attainable error floor.",
            "AGE is evaluated using the original bins and real-record-only rounding, with all generated values retained. No AGE guidance, clipping, rounding of generated ages, or row filtering occurs.",
            "The source archive contains aggregate counts and exact real-reference metrics; it is not an end-to-end private release.",
        ],
    }
    if grouping_scope == "ind_only":
        report.update(grouping_scope="ind_only", grouped_features=["IND"])
        report["scope"].update(grouping_scope="ind_only", grouped_features=["IND"])
        report["interpretation"].insert(0,
            "Only IND guidance is grouped. OCC and the other four categorical guidance vectors remain exactly detailed at the same strength. Both OCC and IND are evaluated at fine and coarse resolutions.")
    for record in records:
        codes, _ = evaluation.evaluation_codes(record["values"], categories)
        metrics, counts = compare_resolutions(codes, holdout_codes, fine_domains, mapping)
        report["samples"].append({**{key: value for key, value in record.items() if key != "values"},
                                  "reference_rows": len(holdout), "metrics": metrics, "coarse_counts": counts})
    report["matched_comparisons"] = matched_comparisons(report["samples"], grouping_scope)
    report["comparison_counts"] = {name: sum(c["comparison_type"] == name for c in report["matched_comparisons"])
                                  for name in ("guided_minus_zero", "grouped_minus_fine")}
    report["aggregate"] = {
        arm: {"generation_draws": 3, "independent_training_fits": 1,
              "metrics": {metric: summary([sample["metrics"][metric] for sample in report["samples"]
                                           if sample["arm"] == arm]) for metric in METRIC_NAMES}}
        for arm, _, _ in conditions}
    report["grouped_minus_fine_aggregate"] = [
        {"strength": strength, "matched_draws": 3,
         "metrics": {metric: summary([comparison["metrics"][metric]["candidate_minus_baseline"]
                                     for comparison in report["matched_comparisons"]
                                     if comparison["comparison_type"] == "grouped_minus_fine"
                                     and comparison["strength"] == strength]) for metric in METRIC_NAMES}}
        for strength in (0.5, 1.0)]
    rng = np.random.default_rng(args.seed)
    for repeat in range(args.real_real_repeats):
        left, right = diagnostics.draw_disjoint_indices(len(train), args.sample_rows, rng)
        require(np.intersect1d(left, right).size == 0, "Real-real sides overlap")
        metrics, _ = compare_resolutions(train_codes[left], train_codes[right], fine_domains, mapping)
        report["real_real"]["results"].append({"repeat_id": repeat, "rows_per_side": args.sample_rows,
                                              "within_repeat_index_overlap_count": 0, "metrics": metrics})
    for source in provenance["files"].values():
        require(diagnostics.sha256(source["path"]) == source["sha256"], "An analysis input or source changed during evaluation")
    for sample in report["samples"]:
        require(diagnostics.sha256(sample["path"]) == sample["sha256"], "A saved sample changed during evaluation")
    report["checks"] = {"full_grid_verified": True, "sample_hashes_match": True,
                        "sample_array_hashes_match": True, "exact_pairing": True,
                        "coarsening_preserves_row_counts": True, "coarse_l1_not_above_fine": True,
                        "inputs_unchanged": True, "same_holdout_reference": True,
                        "no_training_or_new_release": True}
    write_csvs(args.out, report)
    with (args.out / "grouped_diagnostics.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with (args.out / "README.txt").open("x", encoding="utf-8") as handle:
        title = "IND-ONLY GROUPED GUIDANCE" if grouping_scope == "ind_only" else "GROUPED OCC/IND GUIDANCE"
        handle.write(f"{title} DIAGNOSTICS — NONPRIVATE LOCAL RESEARCH\n\n")
        if grouping_scope == "ind_only":
            handle.write("Only IND guidance is grouped; OCC, SEX, RACE, HISPAN, and EDUCD retain their same-strength detailed guidance.\n"
                         "Evaluation still reports both fine and coarse OCC/IND queries using the full public OCC8/IND16 map.\n")
        handle.write(
            "Five conditions, three matched generation draws each, one frozen B fit and one existing cached target.\n"
            "No training, new private target release, model generation, or AGE guidance occurs in this analysis.\n"
            "Each saved array uses the same complete X_test reference. Fine and grouped queries retain every row.\n"
            "L1 = sum_c |p_sample(c) - p_reference(c)|, range 0–2; lower is better.\n"
            "metrics_per_draw.csv reports OCC, IND, OCC x IND, AGE x OCC, AGE x IND, and AGE x OCC x IND in both resolutions.\n"
            "matched_changes.csv contains 12 guided-minus-zero and six grouped-minus-fine comparisons, each on all 12 metrics.\n"
            "A negative candidate-minus-baseline error favors the candidate. Compare guidance methods within one query resolution.\n"
            "Smaller coarse than fine L1 is partly automatic and does not establish more reliable private hints.\n"
            "grouped_diagnostics.json retains source hashes, exact identities, coarse counts, per-draw scores, and descriptive means/ranges.\n"
            "real_real_controls.csv uses the same seeded disjoint-within-repeat X_train draws as the common diagnostics. Repetitions may overlap; they are dependent controls, not an attainable error floor.\n"
            "Three generation draws do not provide between-fit uncertainty. No confidence intervals or p-values are computed.\n"
            "AGE keeps the historical 11 bins; only real rows are rounded after decoding. Generated AGE is never rounded or clipped.\n"
            "Exact reference metrics and counts are nonprivate research outputs. No raw records are copied.\n")
    return report


def run(args):
    require(args.seed >= 0 and 0 <= args.real_real_repeats <= 100 and args.sample_rows >= 1,
            "Require nonnegative seed, 0–100 real-real repeats, and positive sample rows")
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        return run_into(args)
    except Exception as error:
        with (args.out / "failure.json").open("x", encoding="utf-8") as handle:
            json.dump({"status": "failed", "error_type": type(error).__name__, "error": str(error),
                       "training_performed": False, "new_marginal_releases": 0,
                       "partial_outputs_are_not_completed_results": True}, handle, indent=2, allow_nan=False)
            handle.write("\n")
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--grouping", type=Path, required=True)
    parser.add_argument("--grouping-scope", choices=("occ_ind", "ind_only"), default="occ_ind",
                        help="Which guidance vectors were grouped; evaluation uses both OCC/IND resolutions")
    parser.add_argument("--samples-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing output is rejected")
    parser.add_argument("--sample-rows", type=int, default=512)
    parser.add_argument("--real-real-repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261112)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run(args)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f"Grouped diagnostics failed: {error}", file=sys.stderr)
        return 2
    print(f"Completed grouped diagnostics for {report['sample_count']} saved samples, "
          f"six grouped-minus-fine comparisons and {args.real_real_repeats} dependent controls: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
