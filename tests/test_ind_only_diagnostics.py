"""IND-only identities and pairing, using public programmatically generated rows."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_prototype2_diagnostics as common
import run_prototype2_grouped_diagnostics as grouped
import run_prototype2_guidance_sweep as sweep
from test_grouped_diagnostics import metric_samples, public_fixture


def ind_only_record(record):
    result = copy.deepcopy(record)
    for key in ("arm", "condition_id", "record_id"):
        if key in result:
            result[key] = result[key].replace("cached_grouped_occ_ind_all_", "cached_grouped_ind_all_")
    if result["guidance_resolution"] == "grouped_occ_ind":
        result["guidance_resolution"] = "grouped_ind"
    result.update(grouping_scope="ind_only",
                  grouped_features=["IND"] if result["guidance_resolution"] == "grouped_ind" else [])
    return result


def ind_only_manifest(directory):
    args, _, entries, _, _ = public_fixture(directory)
    payload = {"scope": {"grouping_scope": "ind_only", "grouped_features": ["IND"]},
               "public_fixture": True, "samples": [ind_only_record(record) for record in entries]}
    args.samples_manifest.write_text(json.dumps(payload))
    return args.samples_manifest, payload


def test_ind_only_grid_has_distinct_common_pairs_and_six_direct_comparisons():
    samples = [ind_only_record(sample) for sample in metric_samples()]
    common_pairs, unmatched = common.match_records(samples)
    assert unmatched == [] and len(common_pairs) == 12
    expected_arms = {name for name, _, _ in grouped.IND_ONLY_CONDITIONS if name != "zero"}
    assert {candidate["arm"] for _, candidate in common_pairs} == expected_arms
    assert all(baseline["arm"] == "zero" for baseline, _ in common_pairs)
    comparisons = grouped.matched_comparisons(samples, "ind_only")
    direct = [pair for pair in comparisons if pair["comparison_type"] == "grouped_minus_fine"]
    assert len(comparisons) == 18 and len(direct) == 6
    for pair in direct:
        assert pair["candidate_arm"] == pair["baseline_arm"].replace("cached_all_", "cached_grouped_ind_all_")
        assert pair["target_id"] == pair["baseline_target_id"] == "cached_target01"
        assert set(pair["metrics"]) == set(grouped.METRIC_NAMES)
        expected_change = -.25 if pair["strength"] == .5 else .1
        assert all(metric["candidate_minus_baseline"] == pytest.approx(expected_change)
                   for metric in pair["metrics"].values())
    with pytest.raises(ValueError, match="grid is incomplete"):
        grouped.matched_comparisons(samples)
    with pytest.raises(ValueError, match="grid is incomplete"):
        grouped.matched_comparisons(metric_samples(), "ind_only")
    for unplanned in ("cached_grouped_ind_all_s025", "cached_grouped_ind_all_s200"):
        with pytest.raises(ValueError, match="Unsupported frozen"):
            common.comparison_contract(unplanned)


def test_ind_only_manifest_retains_exact_actual_treatment_per_sample(tmp_path):
    path, payload = ind_only_manifest(tmp_path)
    records = grouped.load_records(path, np.asarray(sweep.CATEGORIES), "ind_only")
    assert len(records) == 15
    for record, declared in zip(records, payload["samples"]):
        assert record["grouping_scope"] == "ind_only"
        assert record["grouped_features"] == declared["grouped_features"]
        assert record["array_sha256"] == declared["array_sha256"]
        assert record["manifest_declared_sample_hash_verified"] is True
        assert record["manifest_declared_array_hash_verified"] is True
    with pytest.raises(ValueError, match="Unexpected grouped condition"):
        grouped.load_records(path, np.asarray(sweep.CATEGORIES))


@pytest.mark.parametrize("mutation", [
    "missing_scope", "both_features_in_scope", "missing_record_scope", "grouped_occ",
    "fine_marked_grouped", "old_grouped_arm", "wrong_resolution", "wrong_seed",
])
def test_manifest_rejects_ambiguous_scope_and_other_grouping_study(tmp_path, mutation):
    path, payload = ind_only_manifest(tmp_path)
    sample = payload["samples"][-1]
    if mutation == "missing_scope":
        payload.pop("scope")
    elif mutation == "both_features_in_scope":
        payload["scope"]["grouped_features"] = ["OCC", "IND"]
    elif mutation == "missing_record_scope":
        sample.pop("grouping_scope")
    elif mutation == "grouped_occ":
        sample["grouped_features"] = ["OCC", "IND"]
    elif mutation == "fine_marked_grouped":
        payload["samples"][3]["grouped_features"] = ["IND"]
    elif mutation == "old_grouped_arm":
        sample["arm"] = sample["condition_id"] = "cached_grouped_occ_ind_all_s100"
    elif mutation == "wrong_resolution":
        sample["guidance_resolution"] = "grouped_occ_ind"
    else:
        sample["generation_seed"] += 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        grouped.load_records(path, np.asarray(sweep.CATEGORIES), "ind_only")


def test_old_manifest_cannot_be_silently_selected_for_ind_only(tmp_path):
    args, _, _, _, _ = public_fixture(tmp_path)
    with pytest.raises(ValueError, match="explicitly declare IND-only"):
        grouped.load_records(args.samples_manifest, np.asarray(sweep.CATEGORIES), "ind_only")
