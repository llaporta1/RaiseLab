#!/usr/bin/env python3
"""Separate frozen-B pilot adding one cached private AGE-band hint.

Run historical and zero-AGE replay gates and an active public-target smoke test
before measuring the AGE hint. This is nonprivate local research: a new
mechanism is accounted for separately, not an end-to-end DP release claim.
The login-node --check-files path uses only the standard library.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

from prototype2_gpu_replay_backend import HistoricalGPUBackend, verify_context
import prototype2_age_guidance as age
import prototype2_age_target as target
import run_prototype2_guidance_sweep as sweep

MODE = "age_guidance"
PUBLIC_SMOKE_SEED = 14026
ADDITIONAL_AGE_EPSILON = 1.0 / 6.0
STAGE_ORDER = ["historical_replay", "zero_age_replay", "public_age_smoke",
               "age_target", "generation"]
ARTIFACT_NAMES = ("preflight.json", "plan.json", "replay.json", "age_gates.json",
                  "age_target_receipt.json", "reference.json", "source_provenance.json",
                  "results.json", "sample_manifest.json", "summary.txt")


def build_conditions():
    """Four fixed arms: the AGE effect without and with historical fine C."""
    result = []
    for cid, cat_strength, age_strength in (
            ("zero", 0.0, 0.0), ("cached_all_s100", 1.0, 0.0),
            ("age_only_s100", 0.0, 1.0), ("cached_all_s100_age_s100", 1.0, 1.0)):
        cat_id = "cached_target01" if cat_strength else None
        age_id = "cached_age_target01" if age_strength else None
        result.append({
            "id": cid, "categorical_strength": cat_strength, "age_strength": age_strength,
            "categorical_target_id": cat_id, "age_target_id": age_id,
            "target_id": "+".join(v for v in (cat_id, age_id) if v) or None,
            "active_features": (["AGE"] if age_strength else [])
                               + (list(sweep.FEATURES[1:]) if cat_strength else []),
            "guidance_resolution": "fine", "grouped_features": [],
        })
    return result


def source_hashes():
    root = Path(__file__).resolve().parent
    return {str(root / name): sweep.file_hash(root / name) for name in (
        "run_prototype2_age_guidance.py", "prototype2_age_guidance.py",
        "prototype2_age_target.py", "run_prototype2_guidance_sweep.py",
        "prototype2_gpu_replay_backend.py")}


def make_plan(runner_sources):
    return {
        "mode": MODE, "conditions": build_conditions(), "fixed_before_sampling": True,
        "generation_seeds": list(sweep.GENERATION_SEEDS),
        "reference_seed": sweep.REFERENCE_SEED, "reference_rows": sweep.REFERENCE_ROWS,
        "sample_rows": sweep.SAMPLE_ROWS, "sample_batch": sweep.SAMPLE_BATCH,
        "sampling_steps": sweep.SAMPLING_STEPS, "public_smoke_seed": PUBLIC_SMOKE_SEED,
        "max_log_ratio": 2.0, "probability_floor": 1e-8,
        "age_method": age.method_config(), "age_target_config": target.target_config(),
        "additional_age_epsilon": ADDITIONAL_AGE_EPSILON,
        "new_training_fits": 0, "maximum_new_marginal_releases": 1,
        "include_train_oracle": False, "vocabulary_changed": False,
        "age_guidance": True, "stage_order": STAGE_ORDER,
        "runner_source_sha256": runner_sources,
        "paired_contrasts": [
            {"baseline": "zero", "candidate": "age_only_s100"},
            {"baseline": "cached_all_s100", "candidate": "cached_all_s100_age_s100"}],
        "categorical_configuration": "Historical fine categorical C, strength 1; independent of the IND-only outcome",
        "failure_policy": "Stop on any failed gate. Preserve partial outputs and target cache. Never redraw an incomplete AGE target cache or retry automatically.",
        "privacy": "NONPRIVATE local research. One separate AGE histogram mechanism uses additional epsilon=1/6 under add/remove adjacency. Existing categorical hints are unchanged. This is not a matched-total-budget comparison or an end-to-end DP release.",
    }


class _CaptureBackend:
    """Retain the existing reference and post-sampling RNG for explicit gates."""
    def __init__(self, backend):
        self.backend = backend
        self.reference_ages = None
        self.reference = None
        self.gates = {}

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def sample(self, seed, count, offsets=None):
        import numpy as np
        value, hooks, rng = self.backend.sample(seed, count, offsets)
        if seed == sweep.REFERENCE_SEED and count == sweep.REFERENCE_ROWS:
            sweep._require(offsets is None and self.reference_ages is None,
                           "Unexpected reference reconstruction")
            self.reference_ages = value[:, 0].copy()
        elif count == sweep.SAMPLE_ROWS:
            kind = "B" if offsets is None else "C" if any(np.any(v != 0) for v in offsets) else None
            if kind is not None:
                sweep._require((kind, seed) not in self.gates, "Duplicate historical replay capture")
                self.gates[kind, seed] = (value.copy(), copy.deepcopy(rng))
        return value, hooks, rng

    def normalize_reference(self, array):
        self.reference = self.backend.normalize_reference(array)
        return self.reference


def _require_age_audit(audit, active):
    sweep._require(isinstance(audit, dict) and audit.get("method_id") == age.METHOD_ID
                   and audit.get("active") is active
                   and audit.get("hook_removed") is True
                   and audit.get("raw_logits_preserved") is True,
                   "AGE guidance audit or hook cleanup failed")
    counts = ("hook_calls", "prediction_count", "nonzero_adjustment_count", "clipped_adjustment_count")
    sweep._require(all(type(audit.get(key)) is int and audit[key] >= 0 for key in counts),
                   "AGE guidance audit requires nonnegative integer counts")
    if active:
        expected_hooks = (sweep.SAMPLE_ROWS // sweep.SAMPLE_BATCH) * (2 * sweep.SAMPLING_STEPS - 1)
        minimum, maximum = audit.get("min_sigma_encoded"), audit.get("max_sigma_encoded")
        adjustment = audit.get("max_abs_adjustment_encoded")
        raw = audit.get("max_abs_raw_adjustment_encoded")
        finite = all(type(value) in (int, float) and math.isfinite(value)
                     for value in (minimum, maximum, adjustment, raw))
        sweep._require(audit.get("strength") == 1.0
                       and audit.get("hook_registered") is True
                       and audit["hook_calls"] == expected_hooks
                       and audit["prediction_count"] == expected_hooks * sweep.SAMPLE_BATCH
                       and 0 < audit["nonzero_adjustment_count"] <= audit["prediction_count"]
                       and audit["clipped_adjustment_count"] <= audit["prediction_count"]
                       and finite and 0 < adjustment <= age.AGE_ADJUSTMENT_CAP_ENCODED
                       and raw >= adjustment and 0 < minimum <= maximum,
                       "AGE guidance did not perform a finite bounded active adjustment")
    else:
        sweep._require(audit.get("strength") == 0.0
                       and audit.get("hook_registered") is False
                       and all(audit[key] == 0 for key in counts)
                       and audit.get("max_abs_adjustment_encoded")
                           == audit.get("max_abs_raw_adjustment_encoded") == 0.0
                       and audit.get("min_sigma_encoded") is None
                       and audit.get("max_sigma_encoded") is None,
                       "Strength-zero AGE path was not an exact bypass")


def run_sampling(backend, historical_samples, cached_targets, out, *, ensure_target,
                 age_context=age.guided_age_sampling):
    """Run fixed gates and arms; dependency injection is for public tests only."""
    import numpy as np
    out = Path(out)
    frozen = backend.fingerprint()
    capture = _CaptureBackend(backend)
    baseline_out = out / "baseline"
    baseline_out.mkdir()
    stages = []
    gates = {"status": "running", "stage_order": stages, "zero_age_replays": []}
    sweep._json(out / "age_gates.json", gates)
    baseline = sweep.run_sampling(capture, historical_samples, cached_targets,
                                  baseline_out, mode="replay")
    stages.append("historical_replay")
    gates["historical_replay_passed"] = baseline["replay"]["status"] == "passed"
    sweep._json(out / "replay.json", baseline["replay"])
    reference = capture.reference
    reference_ages = capture.reference_ages
    sweep._require(reference is not None and reference_ages is not None,
                   "Historical replay did not retain its original B reference")
    reference_report = json.loads((baseline_out / "reference.json").read_text())
    reference_report.update({"age_reference_array_sha256": sweep.array_hash(reference_ages),
                             "age_reference_rows": sweep.REFERENCE_ROWS,
                             "age_reference_tails_retained": True})
    sweep._json(out / "reference.json", reference_report)
    reference_digest = sweep.array_hash(reference_ages)
    base_conditions = {c["id"]: c for c in sweep.build_conditions()
                       if c["id"] in ("zero", "cached_all_s100")}
    offsets = {name: sweep.make_condition_offsets(condition, cached_targets,
                                                  reference, backend.make_offsets)
               for name, condition in base_conditions.items()}
    zero_audits = {}
    for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1):
        entry = {"draw_id": draw, "generation_seed": seed}
        for kind, cid in (("B", "zero"), ("C", "cached_all_s100")):
            print(f"Zero-AGE replay: {kind}, draw {draw}/3", flush=True)
            with age_context(backend.model, strength=0.0) as audit:
                value, _, rng = backend.sample(seed, sweep.SAMPLE_ROWS,
                                               None if kind == "B" else offsets[cid])
            _require_age_audit(audit, False)
            expected, expected_rng = capture.gates[kind, seed]
            entry[kind.lower() + "_array_matches"] = sweep._exact(value, expected)
            entry[kind.lower() + "_rng_matches"] = bool(backend.same_rng(rng, expected_rng))
            zero_audits[cid, draw] = copy.deepcopy(audit)
        gates["zero_age_replays"].append(entry)
        sweep._json(out / "age_gates.json", gates, replace=True)
        sweep._require(all(entry[k] for k in ("b_array_matches", "b_rng_matches",
                                              "c_array_matches", "c_rng_matches")),
                       "Zero-AGE replay changed B/C arrays or consumed RNG; no AGE hint measured")
    stages.append("zero_age_replay")
    sweep._require(backend.fingerprint() == frozen, "Zero-AGE replay changed frozen B")

    print("Active public AGE plus historical categorical C smoke before any new private AGE measurement", flush=True)
    with age_context(backend.model, target_probabilities=age.public_fixture_probabilities(),
                     reference_ages=reference_ages, strength=1.0) as smoke_audit:
        smoke, smoke_cat_hooks, _ = backend.sample(PUBLIC_SMOKE_SEED, sweep.SAMPLE_ROWS,
                                                   offsets["cached_all_s100"])
    sweep.validate_sample(smoke, sweep.SAMPLE_ROWS, "Active public AGE smoke")
    sweep._hooks(smoke_cat_hooks, offsets["cached_all_s100"])
    _require_age_audit(smoke_audit, True)
    sweep._require(backend.fingerprint() == frozen, "Public AGE smoke changed frozen B")
    sweep._require(sweep.array_hash(reference_ages) == reference_digest,
                   "Public AGE smoke changed the original B AGE reference; no AGE hint measured")
    stages.append("public_age_smoke")
    gates["public_age_smoke"] = {
        "passed": True, "completed_before_target": True, "sample_rows": sweep.SAMPLE_ROWS,
        "generation_seed": PUBLIC_SMOKE_SEED, "strength": 1.0,
        "categorical_strength": 1.0, "categorical_condition": "cached_all_s100",
        "target": "public uniform integer ages 0 through 100",
        "sample_array_sha256": sweep.array_hash(smoke), "audit": copy.deepcopy(smoke_audit),
        "included_in_experiment": False}
    sweep._json(out / "age_gates.json", gates, replace=True)
    del smoke

    # This callback is the only path to a private AGE query. Complete caches are
    # reused; partial caches fail before TRAIN access, with no automatic redraw.
    payload, receipt, new_releases = ensure_target()
    sweep._require(type(new_releases) is int and new_releases in (0, 1),
                   "Unexpected AGE target release count")
    probabilities = target.validate_target(payload)
    receipt_path = out / "age_target_receipt.json"
    sweep._json(receipt_path, receipt)
    stages.append("age_target")
    gates["age_target"] = {"status": "created" if new_releases else "reused",
        "new_release_count": new_releases, "target_sha256": receipt["target_sha256"],
        "receipt_sha256": sweep.file_hash(receipt_path)}
    sweep._json(out / "age_gates.json", gates, replace=True)

    conditions = build_conditions()
    by_id = {c["id"]: c for c in conditions}
    for condition in conditions:
        cat_key = "cached_all_s100" if condition["categorical_strength"] else "zero"
        condition["categorical_offsets_sha256"] = sweep.vector_hash(offsets[cat_key])
    records = []
    for old in baseline["samples"]:
        record = copy.deepcopy(old)
        condition = by_id[record["condition_id"]]
        record.update({k: v for k, v in condition.items() if k != "id"})
        record["age_guidance_audit"] = zero_audits[record["condition_id"], record["draw_id"]]
        record["age_target_sha256"] = None
        records.append(record)
    sample_dir = out / "samples"
    sample_dir.mkdir()
    for condition in conditions[2:]:
        cid = condition["id"]
        categorical_offsets = offsets["cached_all_s100" if condition["categorical_strength"] else "zero"]
        for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1):
            print(f"Sampling {cid}, draw {draw}/3, seed {seed}", flush=True)
            start = time.monotonic()
            with age_context(backend.model, target_probabilities=probabilities,
                             reference_ages=reference_ages, strength=1.0) as audit:
                value, cat_hooks, _ = backend.sample(seed, sweep.SAMPLE_ROWS, categorical_offsets)
            sweep.validate_sample(value, sweep.SAMPLE_ROWS, cid)
            sweep._hooks(cat_hooks, categorical_offsets)
            _require_age_audit(audit, True)
            sweep._require(backend.fingerprint() == frozen, "Active AGE sampling changed frozen B")
            path = sample_dir / f"{cid}_generation_{draw:02d}.npz"
            backend.save_sample(path, value)
            records.append({
                **{k: v for k, v in condition.items() if k != "id"},
                "arm": cid, "condition_id": cid, "fit_id": sweep.FIT_ID,
                "draw_id": draw, "generation_seed": seed, "model_arm": "B_private",
                "path": str(path.resolve()), "key": "X_synthetic", "n_rows": sweep.SAMPLE_ROWS,
                "sha256": sweep.file_hash(path), "array_sha256": sweep.array_hash(value),
                "hooks": cat_hooks, "age_guidance_audit": copy.deepcopy(audit),
                "age_target_sha256": receipt["target_sha256"],
                "reused_successful_replay": False,
                "sampling_and_save_seconds": time.monotonic() - start,
                "cached_target_l1": sweep._target_distances(value, cached_targets)})
    stages.append("generation")
    sweep._require(stages == STAGE_ORDER, "AGE gate order differs from the fixed plan")
    sweep._require(sweep.array_hash(reference_ages) == reference_digest,
                   "The original B AGE reference changed")
    for record in records:
        sweep._require(sweep.file_hash(record["path"]) == record["sha256"],
                       "A saved experiment sample changed")
        with np.load(record["path"], allow_pickle=False) as archive:
            saved = sweep.validate_sample(archive[record["key"]], sweep.SAMPLE_ROWS,
                                          "Retained AGE experiment sample")
            sweep._require(sweep.array_hash(saved) == record["array_sha256"],
                           "A saved AGE experiment array differs from generation")
            record["age_target_l1"] = age.target_band_l1(saved[:, 0], probabilities)
            record["age_target_evaluation_sha256"] = receipt["target_sha256"]
    gates["status"] = "passed"
    sweep._json(out / "age_gates.json", gates, replace=True)
    scope = {
        "mode": MODE, "independent_training_replicates": 1, "new_training_fits": 0,
        "new_marginal_releases": new_releases, "cached_target_releases_reused": 1,
        "cached_age_target_releases_reused": 1, "additional_age_epsilon": ADDITIONAL_AGE_EPSILON,
        "generation_draws_per_condition": 3, "rows_per_draw": sweep.SAMPLE_ROWS,
        "oracle_target_constructed": False, "age_guidance": True,
        "age_method": age.method_config(), "age_target_sha256": receipt["target_sha256"],
        "privacy": make_plan({})["privacy"],
        "interpretation": "Two matched AGE effects from one trained B and one AGE target: B+AGE minus B, and historical fine C+AGE minus C. Three generation draws do not measure fit or private-target variability."}
    sweep._json(out / "sample_manifest.json", {"format_version": 1, "samples": records, "scope": scope})
    return {
        "status": "complete", "mode": MODE, "conditions": conditions, "samples": records,
        "condition_count": 4, "sample_count": 12, "replay": baseline["replay"],
        "age_gates": gates, "reference_sha256": baseline["reference_sha256"],
        "age_reference_array_sha256": reference_digest, "model_sha256": frozen,
        "model_unchanged": True, "training_performed": False, "new_training_fits": 0,
        "new_marginal_releases": new_releases, "additional_age_epsilon": ADDITIONAL_AGE_EPSILON,
        "cached_age_target_releases_reused": 1, "age_target_sha256": receipt["target_sha256"],
        "age_method": age.method_config(), "age_guidance": True, "scope": scope,
        "generation_seeds": list(sweep.GENERATION_SEEDS), "include_train_oracle": False,
        "vocabulary_changed": False}


def summary(report):
    lines = [
        "SEPARATE FROZEN-B AGE HINT PILOT", "NONPRIVATE LOCAL RESEARCH",
        "Four conditions; three matched 512-row draws each; one existing B fit.",
        "Historical B/C replays, six zero-AGE array/RNG checks, and the active public AGE smoke passed.",
        "The public smoke passed before any new private AGE measurement.",
        "The original fine categorical C uses strength 1; no OCC/IND grouping in this pilot.",
        "AGE uses one cached nine-band hint, epsilon=1/6; strength 1, smoothing 5 years, adjustment cap 10 years.",
        "The cap bounds a denoiser adjustment, not generated ages. No AGE clipping, recoding, or training.",
        f"New AGE marginal releases in this invocation: {report['new_marginal_releases']}.",
        "AGE is an additional-budget pilot, not a matched-total-budget comparison or end-to-end DP release.",
        "Primary comparisons: age_only_s100 minus zero; cached_all_s100_age_s100 minus cached_all_s100.",
        "Use age_comparison for matched holdout scores, AGE tails, relationships, and AGE permutation contrasts.",
        "One fixed fit and one fixed AGE target; no between-fit SD or target-release variability.",
        "AGE target L1 below uses the nine target bands plus <0 and >=101 tail cells (range 0–2).",
        "It measures agreement with the cached hint, not with the real holdout; holdout metrics retain their original bins.", ""]
    for condition in report["conditions"]:
        records = [r for r in report["samples"] if r["condition_id"] == condition["id"]]
        mean_l1 = sum(r["age_target_l1"] for r in records) / len(records)
        lines.append(f"{condition['id']}: mean AGE target L1={mean_l1:.6f}")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "run-dir", "data-npz", "schema", "age-target-cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-files", action="store_true")
    parser.add_argument("--acknowledge-trusted-checkpoint", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    created = False
    try:
        context = verify_context(args.project_root, args.run_dir, args.data_npz, args.schema)
        identity = {"data_npz_sha256": context["input_file_sha256"][context["data_npz"]],
                    "schema_sha256": context["input_file_sha256"][context["schema"]]}
        source_identity = target.current_source_identity()
        cache = args.age_target_cache.expanduser().absolute()
        for original in (Path(context["project_root"]), Path(context["run_dir"])):
            sweep._require(not cache.resolve().is_relative_to(original),
                           "AGE target cache must remain outside the immutable historical trees")
        state = target.inspect_cache(cache, identity, source_identity)
        if args.check_files:
            print(f"FILES VERIFIED: exact historical B, categorical hints, source kits and inputs. AGE target cache is {state['status']}; no numerical imports, checkpoint loading, sampling, or private AGE measurement.")
            return 0
        sweep._require(args.out is not None, "--out is required for generation")
        sweep._require(args.acknowledge_trusted_checkpoint,
                       "Use --acknowledge-trusted-checkpoint only for the original owned checkpoint")
        args.out = args.out.expanduser().absolute()
        for original in (Path(context["project_root"]), Path(context["run_dir"])):
            sweep._require(not args.out.resolve().is_relative_to(original),
                           "AGE job output must remain outside the immutable historical trees")
        sweep._require(not cache.resolve().is_relative_to(args.out.resolve())
                       and not args.out.resolve().is_relative_to(cache.resolve()),
                       "Use a persistent AGE target cache separate from the job output")
        os.umask(0o077)
        args.out.mkdir(parents=True, exist_ok=False)
        created = True
        runner_sources = source_hashes()
        sweep._json(args.out / "preflight.json", context)
        sweep._json(args.out / "plan.json", make_plan(runner_sources))
        sweep._json(args.out / "source_provenance.json", {"runner_source_sha256": runner_sources})
        backend = HistoricalGPUBackend(context, acknowledge_trusted_checkpoint=True, allow_oracle=False)

        def train_age_supplier():
            import numpy as np
            path = Path(context["data_npz"])
            data = path.read_bytes()
            sweep._require(hashlib.sha256(data).hexdigest() == identity["data_npz_sha256"],
                           "TRAIN input changed before AGE measurement")
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                sweep._require(archive["X_train"].shape == (2048, 7), "Unexpected original TRAIN shape")
                return archive["X_train"][:, 0].copy()

        def ensure_target():
            backend.verify_unchanged()
            sweep._require(all(sweep.file_hash(path) == digest for path, digest in runner_sources.items()),
                           "AGE implementation changed before target measurement")
            return target.ensure_age_target(cache, train_age_supplier, identity, source_identity)

        report = run_sampling(backend, backend.load_historical_samples(), backend.cached_targets,
                              args.out, ensure_target=ensure_target)
        unchanged = backend.verify_unchanged()
        final_target = target.inspect_cache(cache, identity, source_identity)
        sweep._require(final_target["status"] == "complete"
                       and final_target["target_sha256"] == report["age_target_sha256"],
                       "AGE target cache changed during sampling")
        sweep._require(all(sweep.file_hash(path) == digest for path, digest in runner_sources.items()),
                       "AGE generation implementation changed during this job")
        report.update({"inputs_unchanged": True, "input_checks": unchanged,
                       "runtime": backend.provenance, "runner_source_sha256": runner_sources})
        sweep._json(args.out / "results.json", report)
        with (args.out / "summary.txt").open("x", encoding="utf-8") as handle:
            handle.write(summary(report))
        sweep._json(args.out / "COMPLETED.json", {
            "status": "complete", "mode": MODE, "replay_passed": True,
            "condition_count": 4, "sample_count": 12, "training_performed": False,
            "new_training_fits": 0, "new_marginal_releases": report["new_marginal_releases"],
            "additional_age_epsilon": ADDITIONAL_AGE_EPSILON,
            "cached_age_target_releases_reused": 1,
            "inputs_unchanged": True, "model_unchanged": True, "age_guidance": True,
            "age_target_sha256": report["age_target_sha256"],
            "artifact_sha256": {name: sweep.file_hash(args.out / name) for name in ARTIFACT_NAMES}})
        print(f"Completed separate AGE pilot: 12 retained outputs in {args.out}", flush=True)
        return 0
    except Exception as error:
        if created:
            sweep._json(args.out / "FAILED.json", {"status": "failed", "error_type": type(error).__name__,
                "error": str(error), "no_automatic_retry": True, "partial_outputs_retained": True,
                "age_target_cache_must_be_preserved": True})
        print(f"AGE pilot stopped: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
