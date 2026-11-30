"""Public generated fixtures for the grouped study's saved-array analysis."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prototype2_evaluation as evaluation
import prototype2_grouped_guidance as grouping
import run_prototype2_diagnostics as common
import run_prototype2_grouped_diagnostics as grouped
import run_prototype2_guidance_sweep as sweep


MAP_PATH = ROOT / "configs/prototype2/raise_occ8_ind16_v1.json"


def public_fixture(directory):
    """Construct explicitly public rows in the real public vocabulary, never private data."""
    mapping = json.loads(MAP_PATH.read_text())
    categories = np.asarray(sweep.CATEGORIES)
    schema = {
        "features": evaluation.FEATURES, "age_transform": "(AGE-50)/50",
        "public_fixture": True, "data_origin": "programmatically_generated_no_real_records",
        "category_domains": {name: list(range(int(count))) for name, count in
                             zip(evaluation.FEATURES[1:], categories)},
        "train_rows": 2048, "test_rows": 512,
    }
    for feature in ("OCC", "IND"):
        schema["category_domains"][feature] = mapping["columns"][feature]["ordered_domain"]
    schema_path = directory / "schema.json"
    schema_path.write_text(json.dumps(schema))
    rng = np.random.default_rng(17)
    def rows(count):
        result = np.zeros((count, 7), dtype=np.float32)
        result[:, 0] = (rng.integers(18, 66, size=count) - 50) / 50
        for column, size in enumerate(categories, 1):
            result[:, column] = rng.integers(0, size, size=count)
        return result
    train, holdout = rows(2048), rows(512)
    data_path = directory / "pilot.npz"
    np.savez(data_path, X_train=train, X_test=holdout, categories=categories)
    entries = []
    for arm, strength, resolution in grouped.CONDITIONS:
        for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1):
            values = rows(512)
            # Keep tails to test the historical AGE handling rather than clipping.
            values[:2, 0] = (-2.0, 1.5)
            path = directory / f"{arm}_{draw}.npz"
            np.savez(path, X_synthetic=values, categories=categories,
                     features=np.asarray(evaluation.FEATURES))
            entries.append({"arm": arm, "condition_id": arm, "fit_id": sweep.FIT_ID,
                            "target_id": None if arm == "zero" else "cached_target01",
                            "draw_id": draw, "generation_seed": seed, "model_arm": "B_private",
                            "path": str(path), "key": "X_synthetic", "n_rows": 512,
                            "strength": strength, "guidance_resolution": resolution,
                            "active_features": [] if arm == "zero" else evaluation.FEATURES[1:],
                            "sha256": common.sha256(path), "array_sha256": sweep.array_hash(values)})
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"samples": entries, "public_fixture": True}))
    args = SimpleNamespace(data_npz=data_path, schema=schema_path, grouping=MAP_PATH,
                           samples_manifest=manifest, out=directory / "out",
                           sample_rows=512, real_real_repeats=20, seed=20261112)
    # Used only under unittest.mock. Production has no public-fixture bypass.
    gate = {"status": "unit_test_public_fixture_only",
            "data_npz_sha256": common.sha256(data_path), "schema_sha256": common.sha256(schema_path)}
    return args, gate, entries, train, holdout


def metric_samples():
    values = {"zero": 1.5, "cached_all_s050": 1.0, "cached_all_s100": .8,
              "cached_grouped_occ_ind_all_s050": .75, "cached_grouped_occ_ind_all_s100": .9}
    samples = []
    for arm, strength, resolution in grouped.CONDITIONS:
        for draw, seed in enumerate(sweep.GENERATION_SEEDS, 1):
            samples.append({"record_id": f"{arm}:{draw}", "arm": arm,
                            "fit_id": sweep.FIT_ID, "target_id": None if arm == "zero" else "cached_target01",
                            "draw_id": draw, "generation_seed": seed, "rows": 512, "reference_rows": 512,
                            "strength": strength, "guidance_resolution": resolution,
                            "metrics": {metric: values[arm] for metric in grouped.METRIC_NAMES}})
    return samples


class GroupedDiagnosticsTests(unittest.TestCase):
    def test_mapping_uses_index_lookup_preserves_rows_and_other_columns(self):
        mapping = {"columns": {"OCC": {"index_to_group": [1, 0, 1], "group_count": 2},
                               "IND": {"index_to_group": [1, 1, 0], "group_count": 2}}}
        domains = np.array([11, 2, 2, 2, 2, 3, 3])
        codes = np.array([[0, 1, 0, 1, 0, 0, 2], [10, 0, 1, 0, 1, 1, 0],
                          [4, 1, 1, 0, 0, 2, 1]])
        before = codes.copy()
        broad, broad_domains = grouped.coarsen_codes(codes, domains, mapping)
        np.testing.assert_array_equal(broad[:, :5], codes[:, :5])
        np.testing.assert_array_equal(broad[:, 5:], [[1, 0], [0, 1], [1, 1]])
        np.testing.assert_array_equal(codes, before)
        np.testing.assert_array_equal(broad_domains, [11, 2, 2, 2, 2, 2, 2])
        counts = grouped.coarse_counts(broad, broad_domains)
        self.assertEqual(counts["OCC"], [1, 2])
        self.assertEqual(counts["IND"], [1, 2])
        self.assertEqual(counts["OCC x IND"], [[0, 1], [1, 1]])
        codes[0, 5] = 3
        with self.assertRaisesRegex(ValueError, "outside"):
            grouped.coarsen_codes(codes, domains, mapping)

    def test_fine_difference_can_disappear_when_query_is_coarsened(self):
        mapping = {"columns": {"OCC": {"index_to_group": [0, 0, 1], "group_count": 2},
                               "IND": {"index_to_group": [0, 0, 1], "group_count": 2}}}
        domains = np.array([11, 2, 2, 2, 2, 3, 3])
        reference = np.zeros((4, 7), dtype=int)
        candidate = reference.copy()
        reference[:, 0] = candidate[:, 0] = 4
        candidate[:, 5:] = 1
        scores, counts = grouped.compare_resolutions(candidate, reference, domains, mapping)
        self.assertTrue(all(scores[f"fine/{name}"] == 2 for name, _ in grouped.QUERY_COLUMNS))
        self.assertTrue(all(scores[f"coarse/{name}"] == 0 for name, _ in grouped.QUERY_COLUMNS))
        self.assertEqual(counts["OCC x IND"], [[4, 0], [0, 0]])

    def test_all_fixed_pairs_have_correct_sign_and_shared_zero(self):
        comparisons = grouped.matched_comparisons(metric_samples())
        self.assertEqual(len(comparisons), 18)
        grouped_pairs = [item for item in comparisons if item["comparison_type"] == "grouped_minus_fine"]
        self.assertEqual(len(grouped_pairs), 6)
        for item in grouped_pairs:
            expected = -.25 if item["strength"] == .5 else .1
            self.assertEqual(item["target_id"], item["baseline_target_id"])
            self.assertEqual(item["candidate_target_id"], "cached_target01")
            for values in item["metrics"].values():
                self.assertAlmostEqual(values["candidate_minus_baseline"], expected)
        zero_pairs = [item for item in comparisons if item["comparison_type"] == "guided_minus_zero"]
        self.assertEqual(len(zero_pairs), 12)
        for draw in (1, 2, 3):
            matching = [item for item in zero_pairs if item["draw_id"] == draw]
            self.assertEqual({item["baseline_record_id"] for item in matching}, {f"zero:{draw}"})
            self.assertTrue(all(item["baseline_target_id"] is None for item in matching))

    def test_pairs_reject_missing_ambiguous_seed_target_or_row_mismatch(self):
        samples = metric_samples()
        for change in ("missing", "duplicate", "seed", "target", "rows", "draw_type"):
            altered = copy.deepcopy(samples)
            if change == "missing":
                altered.pop()
            elif change == "duplicate":
                altered.append(altered[-1])
            elif change == "seed":
                altered[-1]["generation_seed"] += 1
            elif change == "target":
                altered[-1]["target_id"] = "another_target"
            elif change == "rows":
                altered[-1]["rows"] = 511
            else:
                altered[-1]["draw_id"] = "3"
            with self.subTest(change=change), self.assertRaises(ValueError):
                grouped.matched_comparisons(altered)

    def test_common_diagnostics_preserves_new_arm_identities(self):
        samples = metric_samples()
        matches, unmatched = common.match_records(samples)
        self.assertEqual(unmatched, [])
        self.assertEqual(len(matches), 12)
        self.assertEqual({candidate["arm"] for _, candidate in matches},
                         {arm for arm, _, _ in grouped.CONDITIONS if arm != "zero"})
        self.assertTrue(all(baseline["arm"] == "zero" for baseline, _ in matches))
        with self.assertRaisesRegex(ValueError, "Unsupported frozen"):
            common.comparison_contract("cached_grouped_occ_ind_all_s200")

    def test_public_fixture_end_to_end_analysis_and_exact_control_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, gate, entries, train, holdout = public_fixture(Path(temporary))
            with mock.patch.object(grouped.input_gate, "check_inputs", return_value=gate):
                report = grouped.run(args)
            self.assertEqual(report["comparison_counts"], {"guided_minus_zero": 12, "grouped_minus_fine": 6})
            self.assertEqual(report["sample_count"], 15)
            self.assertTrue(all(report["checks"].values()))
            self.assertFalse(report["age_guidance_performed"])
            self.assertEqual(report["grouping"]["mapping_sha256"], grouping.GROUPING_SHA256)
            self.assertEqual(report["reference"]["rows"], 512)
            self.assertEqual(report["reference"]["source"], "full X_test")
            self.assertEqual(report["real_real"]["repeats"], 20)
            self.assertFalse(report["real_real"]["across_repeat_independent"])
            for sample in report["samples"]:
                self.assertEqual(sample["reference_rows"], 512)
                self.assertEqual(sum(sample["coarse_counts"]["OCC"]), 512)
                self.assertEqual(sum(sample["coarse_counts"]["IND"]), 512)
                self.assertEqual(np.asarray(sample["coarse_counts"]["OCC x IND"]).sum(), 512)
                for query, _ in grouped.QUERY_COLUMNS:
                    self.assertLessEqual(sample["metrics"][f"coarse/{query}"], sample["metrics"][f"fine/{query}"] + 1e-12)
            # Independently compare one fine metric against the common evaluator.
            with np.load(entries[0]["path"], allow_pickle=False) as archive:
                values = archive["X_synthetic"]
            standard = evaluation.evaluate_sample(values, holdout, np.asarray(sweep.CATEGORIES), shuffle_repeats=0)
            self.assertEqual(report["samples"][0]["metrics"]["fine/OCC x IND"],
                             standard["marginals"]["two_way"]["OCC x IND"])
            self.assertEqual(report["samples"][0]["metrics"]["fine/AGE x OCC x IND"],
                             standard["marginals"]["three_way"]["AGE x OCC x IND"])
            rng = np.random.default_rng(args.seed)
            left, right = common.draw_disjoint_indices(2048, 512, rng)
            control = evaluation.evaluate_sample(train[left], train[right], np.asarray(sweep.CATEGORIES),
                                                 shuffle_repeats=0, sample_real_records=True)
            self.assertEqual(report["real_real"]["results"][0]["metrics"]["fine/OCC x IND"],
                             control["marginals"]["two_way"]["OCC x IND"])
            self.assertEqual({path.name for path in args.out.iterdir()},
                             {"grouped_diagnostics.json", "metrics_per_draw.csv", "matched_changes.csv",
                              "real_real_controls.csv", "README.txt"})
            for name, count in (("metrics_per_draw.csv", 180), ("matched_changes.csv", 216),
                                ("real_real_controls.csv", 240)):
                with (args.out / name).open(newline="") as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), count)
            with self.assertRaises(FileExistsError):
                grouped.run(args)

    def test_manifest_rejects_wrong_seed_hash_array_and_missing_draw(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, _, entries, _, _ = public_fixture(Path(temporary))
            for field, value in (("generation_seed", 0), ("sha256", "0" * 64),
                                 ("array_sha256", "0" * 64), ("guidance_resolution", "fine")):
                altered = copy.deepcopy(entries)
                altered[-1][field] = value
                args.samples_manifest.write_text(json.dumps({"samples": altered}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    grouped.load_records(args.samples_manifest, np.asarray(sweep.CATEGORIES))
            args.samples_manifest.write_text(json.dumps({"samples": entries[:-1]}))
            with self.assertRaisesRegex(ValueError, "exactly five"):
                grouped.load_records(args.samples_manifest, np.asarray(sweep.CATEGORIES))

    def test_production_path_rejects_public_fixture_before_reporting(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, _, _, _, _ = public_fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "Historical input hash mismatch"):
                grouped.run(args)
            failure = json.loads((args.out / "failure.json").read_text())
            self.assertEqual(failure["status"], "failed")
            self.assertFalse((args.out / "grouped_diagnostics.json").exists())


if __name__ == "__main__":
    unittest.main()
