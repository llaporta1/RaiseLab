#!/usr/bin/env python3
"""Compare detailed with OCC/IND or IND-only grouping using frozen B and hints.

The public map and historical files are verified before any numerical imports or
checkpoint loading. This is nonprivate local research, with no retraining, new
private hint release, TRAIN oracle, or AGE guidance.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from prototype2_gpu_replay_backend import HistoricalGPUBackend, verify_context
import prototype2_grouped_guidance as grouped
import run_prototype2_guidance_sweep as sweep


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "run-dir", "data-npz", "schema", "grouping"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-files", action="store_true")
    parser.add_argument("--acknowledge-trusted-checkpoint", action="store_true")
    parser.add_argument("--grouping-scope", choices=tuple(grouped.GROUPING_SCOPES),
                        default="occ_ind", help="Group OCC and IND, or isolate IND while keeping OCC detailed")
    return parser.parse_args(argv)


def source_hashes():
    root = Path(__file__).resolve().parent
    return {str(root / name): sweep.file_hash(root / name) for name in (
        "run_prototype2_grouped_guidance.py", "prototype2_grouped_guidance.py",
        "run_prototype2_guidance_sweep.py", "prototype2_gpu_replay_backend.py")}


def make_plan(runner_sources, grouping_scope="occ_ind"):
    selected = grouped.grouped_features(grouping_scope)
    prefix = "cached_grouped_ind_all" if grouping_scope == "ind_only" else "cached_grouped_occ_ind_all"
    plan = {
        "mode": grouped.mode_for_scope(grouping_scope), "conditions": grouped.build_conditions(grouping_scope),
        "fixed_before_sampling": True, "generation_seeds": list(sweep.GENERATION_SEEDS),
        "reference_seed": sweep.REFERENCE_SEED, "reference_rows": sweep.REFERENCE_ROWS,
        "sample_rows": sweep.SAMPLE_ROWS, "sample_batch": sweep.SAMPLE_BATCH,
        "sampling_steps": sweep.SAMPLING_STEPS, "max_log_ratio": 2.0,
        "probability_floor": 1e-8, "grouping": grouped.grouping_summary(),
        "grouping_operation": "Sum the existing normalized target and B-reference probabilities within each public group, then form the clipped log ratio and multiply by strength; lift each group offset to every fine category in that group",
        "other_categorical_offsets": "SEX/RACE/HISPAN/EDUCD exactly match the fine control at the same strength",
        "vocabulary_changed": False, "age_guidance": False,
        "include_train_oracle": False, "runner_source_sha256": runner_sources,
        "new_training_fits": 0, "new_marginal_releases": 0,
        "paired_contrasts": [
            {"baseline": "cached_all_s050", "candidate": f"{prefix}_s050", "strength": 0.5},
            {"baseline": "cached_all_s100", "candidate": f"{prefix}_s100", "strength": 1.0},
        ],
        "failure_policy": "Stop, retain partial artifacts, no grid before all historical B/C and zero-guidance gates pass; no retries or redraws",
        "privacy": "NONPRIVATE local research. This reuses and aggregates the existing cached target, with no fresh coarse private measurement or end-to-end DP release claim.",
    }
    if grouping_scope == "ind_only":
        plan.update({"grouping_scope": grouping_scope, "grouped_features": selected,
                     "grouping_operation": "Sum only IND's existing normalized target and B-reference probabilities within its sixteen public groups, then form the clipped log ratio and multiply by strength; lift each IND group offset to its original fine categories",
                     "other_categorical_offsets": "SEX/RACE/HISPAN/EDUCD/OCC exactly match the detailed control at the same strength",
                     "evaluation_grouping": "Both detailed and broad OCC/IND scores use the same public map as the earlier OCC/IND study; only IND guidance is grouped"})
    return plan


def summary(report):
    ind_only = report["mode"] == "grouped_ind_only"
    lines = [
        ("FROZEN-B DETAILED VERSUS IND-ONLY GROUPED GUIDANCE" if ind_only
         else "FROZEN-B FINE VERSUS GROUPED OCC/IND GUIDANCE"),
        "NONPRIVATE LOCAL RESEARCH",
        "Historical B, C, and zero-guidance replay gates passed for all three draws.",
        "Five conditions; three matched 512-row draws each; one existing B fit.",
        "Strengths: 0.5 and 1.0. All six categorical columns receive guidance in active conditions.",
        ("Grouped conditions aggregate only IND target and reference probabilities before the clipped log ratio." if ind_only
         else "Grouped conditions aggregate existing OCC/IND target and reference probabilities before the clipped log ratio."),
        ("B keeps its fine vocabulary; OCC and the other four categorical offsets are identical within strength." if ind_only
         else "B keeps its fine vocabulary; other four categorical offsets are identical within strength."),
        "No new training, private target release, TRAIN oracle, or AGE guidance.",
        "Distances below are to the retained cached hints, not the real holdout. See common and grouped diagnostics for fidelity.",
        "Fine and broad L1 distances describe different category resolutions; compare methods within the same resolution.", "",
    ]
    for condition in report["conditions"]:
        records = [item for item in report["samples"] if item["condition_id"] == condition["id"]]
        lines.append(condition["id"])
        for field, label, names in (("cached_target_l1", "fine cached-target L1", sweep.FEATURES[1:]),
                                    ("coarse_cached_target_l1", "broad cached-target L1", ("OCC", "IND"))):
            lines.append("  " + label + ": " + "; ".join(
                f"{name}={sum(item[field][name] for item in records) / len(records):.6f}" for name in names))
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)
    created = False
    try:
        context = verify_context(args.project_root, args.run_dir, args.data_npz, args.schema)
        mapping, audit = grouped.load_grouping(args.grouping, args.schema)
        if args.check_files:
            if args.grouping_scope == "ind_only":
                print("FILES VERIFIED: exact historical plan, source kits, saved artifacts and inputs; pinned map matches the ordered schema. IND-only guidance uses 266-to-16 groups; OCC keeps its detailed guidance. No numerical imports or checkpoint loading.")
            else:
                print("FILES VERIFIED: exact historical plan, source kits, saved artifacts and inputs; pinned OCC 531-to-8 and IND 266-to-16 map matches the ordered schema. No numerical imports or checkpoint loading.")
            return 0
        sweep._require(args.out is not None, "--out is required for generation")
        sweep._require(args.acknowledge_trusted_checkpoint,
                       "Use --acknowledge-trusted-checkpoint only for the original owned checkpoint")
        args.out = args.out.expanduser().absolute()
        os.umask(0o077)
        args.out.mkdir(parents=True, exist_ok=False)
        created = True
        runner_sources = source_hashes()
        grouping_bytes = Path(audit["mapping_path"]).read_bytes()
        sweep._require(grouped.sha256(grouping_bytes) == grouped.GROUPING_SHA256,
                       "Grouping file changed after validation")
        with (args.out / "grouping.json").open("xb") as handle:
            handle.write(grouping_bytes)
        sweep._json(args.out / "grouping_validation.json", audit)
        sweep._json(args.out / "preflight.json", context)
        sweep._json(args.out / "plan.json", make_plan(runner_sources, args.grouping_scope))
        backend = HistoricalGPUBackend(context, acknowledge_trusted_checkpoint=True,
                                       allow_oracle=False)
        historical = backend.load_historical_samples()
        mode = grouped.mode_for_scope(args.grouping_scope)
        report = sweep.run_sampling(backend, historical, backend.cached_targets, args.out,
                                    mode=mode, grouping=mapping)
        unchanged = backend.verify_unchanged()
        sweep._require(all(sweep.file_hash(path) == digest for path, digest in runner_sources.items()),
                       "Grouped-generation implementation changed during this job")
        sweep._require(sweep.file_hash(audit["mapping_path"]) == grouped.GROUPING_SHA256
                       and sweep.file_hash(args.out / "grouping.json") == grouped.GROUPING_SHA256,
                       "Grouping file changed during this job")
        report.update({"inputs_unchanged": True, "input_checks": unchanged,
                       "runtime": backend.provenance, "runner_source_sha256": runner_sources,
                       "grouping": grouped.grouping_summary(), "age_guidance": False,
                       "vocabulary_changed": False, "include_train_oracle": False})
        if args.grouping_scope == "ind_only":
            report.update({"grouping_scope": "ind_only", "grouped_features": ["IND"]})
        sweep._json(args.out / "results.json", report)
        with (args.out / "summary.txt").open("x", encoding="utf-8") as handle:
            handle.write(summary(report))
        artifact_names = ("preflight.json", "plan.json", "replay.json", "reference.json", "results.json",
                          "summary.txt", "sample_manifest.json", "grouping.json", "grouping_validation.json")
        completion = {
            "status": "complete", "mode": mode, "replay_passed": True,
            "condition_count": report["condition_count"], "sample_count": report["sample_count"],
            "training_performed": False, "new_training_fits": 0, "new_marginal_releases": 0,
            "inputs_unchanged": True, "model_unchanged": True, "age_guidance": False,
            "grouping": grouped.grouping_summary(),
            "artifact_sha256": {name: sweep.file_hash(args.out / name) for name in artifact_names},
        }
        if args.grouping_scope == "ind_only":
            completion.update({"grouping_scope": "ind_only", "grouped_features": ["IND"]})
        sweep._json(args.out / "COMPLETED.json", completion)
        print(f"Completed {mode} guidance: {report['sample_count']} retained outputs in {args.out}", flush=True)
        return 0
    except Exception as error:
        if created:
            sweep._json(args.out / "FAILED.json", {"status": "failed", "error_type": type(error).__name__,
                        "error": str(error), "no_automatic_retry": True, "partial_outputs_retained": True})
        print(f"Grouped guidance stopped: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
