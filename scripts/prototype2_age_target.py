#!/usr/bin/env python3
"""One separately cached AGE histogram for the frozen-B research pilot.

Importing this module and ``inspect_cache`` use only the standard library and
never read TRAIN, draw noise, or create files. The production caller must pass
all historical replay and public active-guidance gates before calling
``ensure_age_target``. Its supplier is invoked only after an exclusive durable
claim. An incomplete cache is never repaired, overwritten, or redrawn.

The new target query has edges 0,18,25,35,45,55,66,75,85,101, so integer age 65
belongs to [55,66). The historical evaluation query still uses a 65 boundary;
it is a different query and is not changed here. Every TRAIN age is retained.
There is no 18--65 cohort filter and no clipping of records or generated ages.

This module implements one additional nominal (epsilon=1/6, delta=0) histogram
mechanism under add/remove adjacency. It does not certify an end-to-end DP
release for the surrounding NONPRIVATE LOCAL RESEARCH workflow.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat


AGE_TARGET_EDGES = (0, 18, 25, 35, 45, 55, 66, 75, 85, 101)
PUBLIC_AGE_MIN = 0
PUBLIC_AGE_MAX = 100
EPSILON_AGE = 1.0 / 6.0
DELTA_AGE = 0.0
L1_SENSITIVITY = 1.0
LAPLACE_SCALE = 6.0
COUNT_PSEUDOCOUNT = 0.001
INTEGER_TOLERANCE_YEARS = 1e-4
MECHANISM = "one_laplace_age_histogram_vector_add_remove_research"
POSTPROCESSING = "max(noisy_counts,0)+fixed_pseudocount; normalize noisy vector"
MAX_JSON_BYTES = 64 * 1024
CACHE_FILENAMES = frozenset({"CLAIMED.json", "target.json", "receipt.json", "COMPLETED.json"})
_INPUT_KEYS = frozenset({"data_npz_sha256", "schema_sha256"})
_SOURCE_KEYS = frozenset({"age_target_module_sha256"})
_IMPORTED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def target_config():
    """Return a fresh copy of the entire public, fixed target specification."""
    return {
        "format_version": 1,
        "mechanism": MECHANISM,
        "features": ["AGE"],
        "target_edges_years": list(AGE_TARGET_EDGES),
        "public_integer_age_support": {"min": PUBLIC_AGE_MIN, "max": PUBLIC_AGE_MAX, "step": 1},
        "bin_convention": "left_closed_right_open",
        "age_transform": "(AGE-50)/50",
        "real_age_decoding": "50+50*x; round only within fixed integer tolerance; retain every row",
        "integer_tolerance_years": INTEGER_TOLERANCE_YEARS,
        "epsilon_marginals": EPSILON_AGE,
        "delta_marginals": DELTA_AGE,
        "epsilon_per_histogram": EPSILON_AGE,
        "l1_sensitivity_per_histogram": L1_SENSITIVITY,
        "laplace_scale_per_cell": LAPLACE_SCALE,
        "count_pseudocount": COUNT_PSEUDOCOUNT,
        "postprocessing": POSTPROCESSING,
        "randomness": "undisclosed secrets.randbits(128) seed for numpy.random.default_rng",
        "formal_end_to_end_dp_claimed": False,
    }


def current_source_identity():
    """Identify this exact source; fail if it changed since this import."""
    current = _sha256(Path(__file__).read_bytes())
    _require(current == _IMPORTED_SOURCE_SHA256,
             "AGE target module changed after import; restart with the pinned source")
    return {"age_target_module_sha256": current}


def _identity(value, keys, name):
    _require(isinstance(value, dict) and set(value) == keys,
             f"AGE target {name} identity keys differ")
    _require(all(isinstance(item, str) and re.fullmatch(r"[0-9a-f]{64}", item)
                 for item in value.values()), f"AGE target {name} identity requires SHA256 hashes")
    return dict(value)


def _identities(input_identity, source_identity):
    inputs = _identity(input_identity, _INPUT_KEYS, "input")
    source = _identity(source_identity, _SOURCE_KEYS, "source")
    _require(source == current_source_identity(), "AGE target source identity differs from this module")
    return inputs, source


def validate_target(payload):
    """Validate the exact public recipe and return nine probabilities; stdlib only."""
    config = target_config()
    _require(isinstance(payload, dict) and set(payload) == set(config) | {"probabilities"},
             "AGE target fields differ from the fixed public payload")
    actual_config = {key: payload[key] for key in config}
    _require(_json_bytes(actual_config) == _json_bytes(config), "AGE target configuration differs")
    probabilities = payload["probabilities"]
    _require(isinstance(probabilities, dict) and set(probabilities) == {"AGE"},
             "AGE target requires exactly one named probability vector")
    values = probabilities["AGE"]
    _require(isinstance(values, list) and len(values) == len(AGE_TARGET_EDGES) - 1,
             "AGE target requires exactly nine probabilities")
    _require(all(type(value) in (int, float) and math.isfinite(value) and value > 0
                 for value in values), "AGE target probabilities must be finite and positive")
    _require(math.isclose(math.fsum(values), 1.0, rel_tol=0.0, abs_tol=1e-12),
             "AGE target probabilities must sum to one")
    return list(values)


def _counts_from_encoded_age(encoded_age):
    """Count all real encoded ages once; repair only float32 integer roundoff."""
    import numpy as np

    values = np.asarray(encoded_age)
    _require(values.ndim == 1 and values.dtype.kind in "iuf",
             "TRAIN AGE supplier must return a one-dimensional real numeric vector")
    values = values.astype(np.float64, copy=False)
    _require(bool(np.isfinite(values).all()), "TRAIN AGE must be finite")
    decoded = 50.0 + 50.0 * values
    _require(bool(np.isfinite(decoded).all()), "Decoded TRAIN AGE must be finite")
    integers = np.rint(decoded)
    _require(bool((np.abs(decoded - integers) <= INTEGER_TOLERANCE_YEARS).all()),
             "TRAIN AGE is not within the fixed integer-encoding tolerance")
    _require(bool(((integers >= PUBLIC_AGE_MIN) & (integers <= PUBLIC_AGE_MAX)).all()),
             "TRAIN AGE is outside the public integer support 0 through 100")
    indices = np.searchsorted(AGE_TARGET_EDGES, integers, side="right") - 1
    _require(bool(((indices >= 0) & (indices < len(AGE_TARGET_EDGES) - 1)).all()),
             "Every TRAIN AGE must belong to exactly one public target bin")
    counts = np.bincount(indices, minlength=len(AGE_TARGET_EDGES) - 1)
    _require(int(counts.sum()) == len(values), "AGE histogram must retain every TRAIN row")
    return counts


def _create_target_from_counts(counts, *, rng=None):
    """Internal mechanism helper; RNG injection is reserved for public unit tests.

    The production cache function never exposes or forwards an RNG override.
    A fresh undisclosed OS-random seed is used once, only after the cache claim.
    Neither counts, the number of rows, raw noise, nor the seed enter the payload.
    """
    import numpy as np

    values = np.asarray(counts)
    _require(values.shape == (len(AGE_TARGET_EDGES) - 1,) and values.dtype.kind in "iuf",
             "AGE histogram requires nine real count values")
    values = values.astype(np.float64, copy=False)
    _require(bool(np.isfinite(values).all()) and bool((values >= 0).all())
             and bool((values == np.rint(values)).all()),
             "AGE histogram counts must be finite nonnegative integers")
    if rng is None:
        rng = np.random.default_rng(secrets.randbits(128))
    noise = np.asarray(rng.laplace(loc=0.0, scale=LAPLACE_SCALE, size=len(values)), dtype=np.float64)
    _require(noise.shape == values.shape and bool(np.isfinite(noise).all()),
             "AGE histogram noise draw must contain nine finite values")
    positive = np.maximum(values + noise, 0.0) + COUNT_PSEUDOCOUNT
    total = float(positive.sum())
    _require(bool(np.isfinite(positive).all()) and math.isfinite(total) and total > 0,
             "AGE histogram postprocessing must be finite; no retry is permitted")
    payload = target_config()
    payload["probabilities"] = {"AGE": (positive / total).tolist()}
    validate_target(payload)
    return payload


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key in AGE target cache")
        result[key] = value
    return result


def _cache_path(cache_dir):
    path = Path(cache_dir).expanduser()
    _require(not path.is_symlink(), "AGE target cache directory must not be a symlink")
    return path.resolve(strict=False)


def _read_json(path):
    metadata = path.lstat()
    _require(stat.S_ISREG(metadata.st_mode) and stat.S_IMODE(metadata.st_mode) == 0o600,
             "AGE target cache files must be regular, nonsymlink files with mode 0600")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as handle:
        opened = os.fstat(handle.fileno())
        _require(opened.st_ino == metadata.st_ino and opened.st_dev == metadata.st_dev,
                 "AGE target cache file changed while being opened")
        data = handle.read(MAX_JSON_BYTES + 1)
    _require(0 < len(data) <= MAX_JSON_BYTES, "AGE target cache JSON size is invalid")
    value = json.loads(data, object_pairs_hook=_unique_pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite AGE cache JSON")))
    _require(isinstance(value, dict), "AGE target cache JSON must be an object")
    return value, data


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _valid_timestamp(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00").tzinfo == timezone.utc
    except ValueError:
        return False


def inspect_cache(cache_dir, input_identity, source_identity):
    """Read-only preflight: return absent or a fully validated complete cache.

    Incomplete, modified, incompatible, or ambiguous directories fail closed.
    This function imports no numerical package and performs no measurement or
    writes. Hashes in receipts are research provenance, not DP release content.
    """
    inputs, source = _identities(input_identity, source_identity)
    path = _cache_path(cache_dir)
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return {"status": "absent", "cache_dir": str(path)}
    _require(stat.S_ISDIR(metadata.st_mode) and stat.S_IMODE(metadata.st_mode) == 0o700,
             "AGE target cache must be a nonsymlink directory with mode 0700")
    _require({entry.name for entry in path.iterdir()} == CACHE_FILENAMES,
             "AGE target cache is incomplete or has unexpected files; no redraw or automatic repair")
    loaded = {name: _read_json(path / name) for name in sorted(CACHE_FILENAMES)}
    claim, claim_bytes = loaded["CLAIMED.json"]
    payload, target_bytes = loaded["target.json"]
    receipt, receipt_bytes = loaded["receipt.json"]
    marker, _ = loaded["COMPLETED.json"]
    config = target_config()
    _require(set(claim) == {"format_version", "status", "claimed_at_utc", "input_identity",
                            "source_identity", "config"}, "AGE target claim fields differ")
    _require(type(claim["format_version"]) is int and claim["format_version"] == 1
             and claim["status"] == "claimed" and _valid_timestamp(claim["claimed_at_utc"]),
             "AGE target claim is invalid")
    _require(claim["input_identity"] == inputs and claim["source_identity"] == source,
             "AGE target claim input/source identity differs")
    _require(_json_bytes(claim["config"]) == _json_bytes(config), "AGE target claim configuration differs")
    validate_target(payload)
    expected_receipt = {
        "format_version": 1, "status": "complete", "mechanism": MECHANISM,
        "release_count": 1, "target_sha256": _sha256(target_bytes),
        "claim_sha256": _sha256(claim_bytes), "config_sha256": _sha256(_json_bytes(config)),
        "config": config, "input_identity": inputs, "source_identity": source,
    }
    _require(set(receipt) == set(expected_receipt) | {"created_at_utc"}
             and _valid_timestamp(receipt.get("created_at_utc")), "AGE target receipt fields differ")
    _require(_json_bytes({key: receipt[key] for key in expected_receipt}) == _json_bytes(expected_receipt),
             "AGE target receipt identity, configuration, or file hash differs")
    expected_marker = {
        "format_version": 1, "status": "complete", "files_sha256": {
            "CLAIMED.json": _sha256(claim_bytes), "target.json": _sha256(target_bytes),
            "receipt.json": _sha256(receipt_bytes),
        },
    }
    _require(_json_bytes(marker) == _json_bytes(expected_marker), "AGE target completion hash manifest differs")
    return {"status": "complete", "cache_dir": str(path), "payload": payload,
            "receipt": receipt, "target_sha256": _sha256(target_bytes)}


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_exclusive_json(path, value):
    """Durably publish a complete file with no overwrite, even after a race."""
    data = _json_bytes(value)
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                         | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    # Hard-link publication is atomic and fails if the destination exists.
    # os.replace would overwrite an existing release and is deliberately unused.
    os.link(temporary, path, follow_symlinks=False)
    temporary.unlink()
    _fsync_directory(path.parent)
    return _sha256(data)


def ensure_age_target(cache_dir, train_age_supplier, input_identity, source_identity):
    """Return (payload, receipt, number_of_new_releases), drawing at most once.

    ``train_age_supplier`` must return only the verified TRAIN encoded AGE
    column as a one-dimensional numeric vector. It is never called on reuse or
    preflight failure. This public API has no RNG, seed, or recovery override.
    Reuse returns 0; creation returns 1. The immutable receipt always records the
    one original release. Any failed creation leaves a blocking partial cache.
    """
    inputs, source = _identities(input_identity, source_identity)
    state = inspect_cache(cache_dir, inputs, source)
    if state["status"] == "complete":
        return state["payload"], state["receipt"], 0
    _require(callable(train_age_supplier), "AGE target creation requires a deferred TRAIN AGE supplier")
    path = Path(state["cache_dir"])
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        path.mkdir(mode=0o700, exist_ok=False)
    except FileExistsError:
        # Another process may have completed between inspection and claiming.
        # An in-progress claim fails immediately; there is no second noise draw.
        state = inspect_cache(path, inputs, source)
        _require(state["status"] == "complete", "AGE target cache claim was not acquired")
        return state["payload"], state["receipt"], 0
    path.chmod(0o700)
    _fsync_directory(path.parent)
    config = target_config()
    claim = {"format_version": 1, "status": "claimed", "claimed_at_utc": _timestamp(),
             "input_identity": inputs, "source_identity": source, "config": config}
    claim_sha = _atomic_exclusive_json(path / "CLAIMED.json", claim)

    # No private data are requested before the exclusive durable claim above.
    counts = _counts_from_encoded_age(train_age_supplier())
    payload = _create_target_from_counts(counts)
    _identities(inputs, source)
    target_sha = _atomic_exclusive_json(path / "target.json", payload)
    receipt = {
        "format_version": 1, "status": "complete", "created_at_utc": _timestamp(),
        "mechanism": MECHANISM, "release_count": 1, "target_sha256": target_sha,
        "claim_sha256": claim_sha, "config_sha256": _sha256(_json_bytes(config)),
        "config": config, "input_identity": inputs, "source_identity": source,
    }
    receipt_sha = _atomic_exclusive_json(path / "receipt.json", receipt)
    marker = {"format_version": 1, "status": "complete", "files_sha256": {
        "CLAIMED.json": claim_sha, "target.json": target_sha, "receipt.json": receipt_sha}}
    _atomic_exclusive_json(path / "COMPLETED.json", marker)
    state = inspect_cache(path, inputs, source)
    return state["payload"], state["receipt"], 1
