#!/usr/bin/env python3
"""Public OCC/IND grouping and fixed frozen-B grouped-guidance contract.

Importing and validating this module uses only the standard library. Numerical
imports occur only when constructing offsets or evaluating saved samples.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

GROUPING_ID = "raise_occ8_ind16_v1"
GROUPING_SHA256 = "89cc4a8c5aceee53f3d9705e39e2c9dacd0776c74471c1629a3ad1fbe74ae740"
EXPECTED_FEATURES = ["AGE", "SEX", "RACE", "HISPAN", "EDUCD", "OCC", "IND"]
EXPECTED_COUNTS = {"OCC": (531, 8), "IND": (266, 16)}
MILITARY = {"OCC": {9800, 9810, 9825, 9830},
            "IND": {9670, 9680, 9690, 9770, 9780, 9790, 9870}}
MAX_JSON_BYTES = 2 * 1024 * 1024
GROUPING_SCOPES = {"occ_ind": ("OCC", "IND"), "ind_only": ("IND",)}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def ordered_hash(codes):
    return sha256(json.dumps(codes, separators=(',', ':'), ensure_ascii=True).encode())


def json_bytes(path):
    data = Path(path).read_bytes()
    return json.loads(data), data


def validate_mapping(mapping, schema):
    """Return audit results or fail on any incomplete, reordered, or wrong map."""
    require(mapping.get('format_version') == 1, 'Unsupported mapping format')
    require(mapping.get('mapping_id') == 'raise_occ8_ind16_v1', 'Unexpected mapping ID')
    require(mapping.get('unknown_code_policy') == 'fail', 'Unknown codes must fail')
    require(set(mapping.get('columns', {})) == {'OCC', 'IND'}, 'Expected OCC and IND only')
    require(schema.get('features') == EXPECTED_FEATURES, 'Schema feature order differs from frozen B')
    require(isinstance(schema.get('category_domains'), dict), 'Missing schema category_domains')
    result = {}
    for column, (n_fine, n_groups) in EXPECTED_COUNTS.items():
        domain = schema['category_domains'].get(column)
        data = mapping['columns'][column]
        require(isinstance(domain, list), f'{column}: missing domain list')
        require(all(type(code) is int for code in domain), f'{column}: codes must be integers')
        require(len(domain) == n_fine and len(set(domain)) == n_fine,
                f'{column}: expected {n_fine} unique codes')
        require(data.get('fine_category_count') == n_fine, f'{column}: wrong declared fine count')
        require(data.get('group_count') == n_groups, f'{column}: wrong declared group count')
        expected = data.get('ordered_domain')
        require(expected == domain, f'{column}: ordered domain differs; do not reorder or recode inputs')
        require(data.get('ordered_domain_sha256') == ordered_hash(domain), f'{column}: domain hash differs')
        groups, records = data.get('groups', []), data.get('records', [])
        require(len(groups) == n_groups, f'{column}: group count differs')
        require([g.get('group_index') for g in groups] == list(range(n_groups)),
                f'{column}: group indices must be consecutive and ordered')
        require([g.get('group_id') for g in groups] == [f'{column}_{i:02d}' for i in range(n_groups)],
                f'{column}: unexpected group identifiers')
        require(len(records) == n_fine, f'{column}: incomplete mapping records')
        require([r.get('schema_category_index') for r in records] == list(range(n_fine)),
                f'{column}: schema index mismatch')
        require([r.get('raw_code') for r in records] == domain, f'{column}: record/code order mismatch')
        for r in records:
            gi = r.get('group_index')
            require(type(gi) is int and 0 <= gi < n_groups, f'{column}: invalid group index')
            require(r.get('group_id') == groups[gi]['group_id'], f'{column}: inconsistent group ID')
            require(r.get('group_label') == groups[gi]['group_label'], f'{column}: inconsistent group label')
            require(isinstance(r.get('label'), str) and r['label'], f'{column}: missing fine label')
            require(r.get('raw_code_text') == f"{r['raw_code']:04d}", f'{column}: display code mismatch')
        indices = [r['group_index'] for r in records]
        require(data.get('index_to_group') == indices, f'{column}: index lookup differs from records')
        counts = Counter(indices)
        for g in groups:
            gi = g['group_index']
            codes = [r['raw_code'] for r in records if r['group_index'] == gi]
            require(counts[gi] > 0, f'{column}: empty group')
            require(g.get('number_of_fine_codes') == counts[gi], f'{column}: incorrect group size')
            require(g.get('codes') == codes, f'{column}: group membership differs from records')
        lookup = {r['raw_code']: r['group_index'] for r in records}
        require(groups[lookup[0]]['codes'] == [0], f'{column}: N/A must remain separate')
        require(groups[lookup[9920]]['codes'] == [9920], f'{column}: 9920 must remain separate')
        military_indices = {lookup[code] for code in MILITARY[column]}
        require(len(military_indices) == 1, f'{column}: military codes split across groups')
        require(set(groups[next(iter(military_indices))]['codes']) == MILITARY[column],
                f'{column}: military group has wrong members')
        if column == 'IND':
            require(all(lookup[code] == 6 for code in (570, 580, 590, 670, 680, 690)),
                    'IND: all six utilities codes must be in transportation/warehousing/utilities')
            require(480 not in lookup and 6672 not in lookup, 'IND: public source extras entered fixed vocabulary')
        result[column] = {
            'fine_category_count': n_fine, 'group_count': n_groups,
            'exact_ordered_schema_match': True, 'one_group_per_code': True,
            'ordered_domain_sha256': ordered_hash(domain),
            'index_to_group': indices,
            'group_counts': {g['group_id']: counts[g['group_index']] for g in groups},
        }
    return result



def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path):
    data = Path(path).read_bytes()
    require(0 < len(data) <= MAX_JSON_BYTES, "Grouping/schema JSON size is invalid")
    value = json.loads(data, object_pairs_hook=_unique_pairs)
    require(isinstance(value, dict), "Grouping/schema JSON must be an object")
    return value, data


def load_grouping(path, schema_path):
    """Return (mapping, audit) after pinned-byte and exact ordered-schema checks."""
    path, schema_path = Path(path).resolve(strict=True), Path(schema_path).resolve(strict=True)
    mapping, mapping_bytes = _read_json(path)
    require(sha256(mapping_bytes) == GROUPING_SHA256,
            "Grouping SHA256 differs from the prepared raise_occ8_ind16_v1 map")
    schema, schema_bytes = _read_json(schema_path)
    columns = validate_mapping(mapping, schema)
    audit = {
        "validation_scope": "Public mapping and exact schema only; no records or checkpoint loaded",
        "mapping_id": GROUPING_ID, "mapping_sha256": sha256(mapping_bytes),
        "mapping_path": str(path), "schema_sha256": sha256(schema_bytes),
        "schema_path": str(schema_path), "actual_schema_file_checked": True,
        "exact_ordered_schema_match": True, "columns": columns,
        "validation_applies_no_guidance": True,
    }
    return mapping, audit


def grouping_summary():
    return {"mapping_id": GROUPING_ID, "mapping_sha256": GROUPING_SHA256,
            "columns": {name: {"fine_category_count": counts[0], "group_count": counts[1]}
                        for name, counts in EXPECTED_COUNTS.items()}}


def grouped_features(grouping_scope="occ_ind"):
    require(isinstance(grouping_scope, str) and grouping_scope in GROUPING_SCOPES,
            "Unknown grouping scope")
    return list(GROUPING_SCOPES[grouping_scope])


def mode_for_scope(grouping_scope="occ_ind"):
    grouped_features(grouping_scope)
    return "grouped_ind_only" if grouping_scope == "ind_only" else "grouped"


def build_conditions(grouping_scope="occ_ind"):
    """The five prespecified conditions; zero and fine s100 retain replay draws."""
    grouped_features(grouping_scope)
    grouped_resolution, grouped_prefix = (
        ("grouped_ind", "cached_grouped_ind_all") if grouping_scope == "ind_only"
        else ("grouped_occ_ind", "cached_grouped_occ_ind_all"))
    result = [{"id": "zero", "target_kind": None, "strength": 0.0,
               "mask": "none", "active_features": [], "guidance_resolution": "none"}]
    for resolution, prefix in (("fine", "cached_all"),
                               (grouped_resolution, grouped_prefix)):
        for strength, suffix in ((0.5, "050"), (1.0, "100")):
            result.append({"id": f"{prefix}_s{suffix}", "target_kind": "cached",
                           "strength": strength, "mask": "all",
                           "active_features": list(EXPECTED_FEATURES[1:]),
                           "guidance_resolution": resolution})
    return result


def aggregate_probabilities(vector, column_mapping):
    """Sum existing normalized fine probabilities, without added smoothing."""
    import numpy as np
    values = np.asarray(vector, dtype=np.float64)
    indices = np.asarray(column_mapping["index_to_group"], dtype=np.int64)
    count = column_mapping["group_count"]
    require(values.shape == indices.shape and values.ndim == 1
            and np.isfinite(values).all() and np.all(values > 0)
            and np.isclose(values.sum(), 1.0, rtol=0, atol=1e-10),
            "Expected positive normalized fine probabilities in schema order")
    require(type(count) is int and count > 0 and np.all(indices >= 0)
            and np.all(indices < count), "Invalid index-to-group lookup")
    result = np.bincount(indices, weights=values, minlength=count).astype(np.float64)
    require(result.shape == (count,) and np.isfinite(result).all()
            and np.all(result > 0) and np.isclose(result.sum(), 1.0, rtol=0, atol=1e-10),
            "Aggregated probabilities must remain positive and normalized")
    return result


def make_condition_offsets(condition, targets, reference, make_offsets_fn, mapping,
                           grouping_scope="occ_ind"):
    """Aggregate probabilities before logging; lift one group offset to its codes.

    AGE receives no offset. Every categorical feature outside the selected
    scope retains exactly the fine control's same-strength offset. In the
    IND-only study this includes all 531 detailed OCC offsets. The original
    output vocabularies remain unchanged.
    """
    import numpy as np
    from run_prototype2_guidance_sweep import make_condition_offsets as fine_offsets
    selected = grouped_features(grouping_scope)
    expected = {item["id"]: item for item in build_conditions(grouping_scope)}
    require(condition.get("id") in expected, "Unplanned grouped-experiment condition")
    require(all(condition.get(key) == value for key, value in expected[condition["id"]].items()),
            "Grouped-experiment condition differs from the fixed plan")
    fine = fine_offsets(condition, targets, reference, make_offsets_fn)
    if condition["guidance_resolution"] in ("none", "fine"):
        return fine
    selected_indices = [(index, name) for index, name in enumerate(EXPECTED_FEATURES[1:])
                        if name in selected]
    coarse_targets = [np.asarray(value, dtype=np.float64).copy() for value in targets]
    coarse_reference = [np.asarray(value, dtype=np.float64).copy() for value in reference]
    for index, name in selected_indices:
        coarse_targets[index] = aggregate_probabilities(targets[index], mapping["columns"][name])
        coarse_reference[index] = aggregate_probabilities(reference[index], mapping["columns"][name])
    raw = make_offsets_fn(coarse_targets, coarse_reference, strength=condition["strength"],
                          max_log_ratio=2.0, prob_floor=1e-8)
    require(len(raw) == 6, "Historical offset constructor did not return six vectors")
    for index, name in enumerate(EXPECTED_FEATURES[1:]):
        if name in selected:
            continue
        value = np.asarray(raw[index], dtype=np.float64)
        require(value.shape == fine[index].shape and value.tobytes() == fine[index].tobytes(),
                f"Grouping unexpectedly changed the detailed {name} offset")
    result = [value.copy() for value in fine]
    for index, name in selected_indices:
        column = mapping["columns"][name]
        value = np.asarray(raw[index], dtype=np.float64)
        require(value.shape == (column["group_count"],) and np.isfinite(value).all(),
                f"Invalid grouped offset for {name}")
        result[index] = value[np.asarray(column["index_to_group"], dtype=np.int64)].copy()
        require(result[index].shape == fine[index].shape,
                f"Grouped guidance changed the trained vocabulary for {name}")
    return result


def coarse_target_distances(sample, targets, mapping):
    """Broad OCC/IND histogram L1 to the same aggregated cached hints (not holdout)."""
    import numpy as np
    result = {}
    for index, name in ((4, "OCC"), (5, "IND")):
        column = mapping["columns"][name]
        lookup = np.asarray(column["index_to_group"], dtype=np.int64)
        codes = np.asarray(sample[:, index + 1])
        require(np.isfinite(codes).all() and np.all(codes == np.floor(codes))
                and np.all(codes >= 0) and np.all(codes < len(lookup)),
                f"Invalid fine sample codes for {name}")
        histogram = np.bincount(lookup[codes.astype(np.int64)],
                                minlength=column["group_count"]).astype(np.float64) / len(sample)
        result[name] = float(np.abs(histogram - aggregate_probabilities(targets[index], column)).sum())
    return result
