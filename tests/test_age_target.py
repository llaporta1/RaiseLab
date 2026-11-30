"""AGE target mechanism/cache checks using public, generated ages only.

No historical private records, GPU checkpoint, actual private release, or
production gate override is used. Randomness is mocked only inside tests.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import inspect
import json
from pathlib import Path
import stat
import subprocess
import sys
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prototype2_age_target as target


def encode(ages):
    return ((np.asarray(ages, dtype=np.float64) - 50) / 50).astype(np.float32)


@pytest.fixture
def identities():
    inputs = {"data_npz_sha256": hashlib.sha256(b"public generated data").hexdigest(),
              "schema_sha256": hashlib.sha256(b"public generated schema").hexdigest()}
    return inputs, target.current_source_identity()


@pytest.fixture
def noise(monkeypatch):
    # Finish NumPy's lazy random-module initialization before spying on the
    # one seed explicitly requested by our mechanism.
    random_module = np.random
    generator = Mock()
    generator.laplace.return_value = np.zeros(9, dtype=np.float64)
    seed = Mock(return_value=123456789012345678901234567890)
    constructor = Mock(return_value=generator)
    monkeypatch.setattr(target.secrets, "randbits", seed)
    monkeypatch.setattr(random_module, "default_rng", constructor)
    return generator, seed, constructor


def create_cache(path, identities):
    return target.ensure_age_target(path, lambda: encode(range(101)), *identities)


def snapshot(path):
    return {item.name: item.read_bytes() for item in path.iterdir()}


def test_public_bins_keep_age_65_and_cover_every_integer_once():
    assert target.AGE_TARGET_EDGES == (0, 18, 25, 35, 45, 55, 66, 75, 85, 101)
    counts = target._counts_from_encoded_age(encode(range(101)))
    np.testing.assert_array_equal(counts, [18, 7, 10, 10, 10, 11, 9, 10, 16])
    assert counts.sum() == 101
    boundaries = target._counts_from_encoded_age(encode([0, 17, 18, 55, 65, 66, 75, 85, 100]))
    np.testing.assert_array_equal(boundaries, [2, 1, 0, 0, 0, 2, 1, 1, 2])


def test_float32_rounding_repairs_integer_encoding_without_filtering_or_clipping():
    ages = np.arange(101, dtype=np.int64)
    encoded = encode(ages)
    assert np.any(50 + 50 * encoded.astype(np.float64) != ages)
    before = encoded.tobytes()
    assert target._counts_from_encoded_age(encoded).sum() == len(ages)
    assert encoded.tobytes() == before
    np.testing.assert_array_equal(target._counts_from_encoded_age([]), np.zeros(9, dtype=int))


@pytest.mark.parametrize("bad", [
    [float("nan")], [float("inf")], [1.02], [-1.02], [0.01],
    [[0.0]], [True], ["0.0"], [0j],
])
def test_noninteger_nonfinite_outside_or_wrong_shape_ages_are_rejected(bad):
    with pytest.raises(ValueError):
        target._counts_from_encoded_age(bad)


def test_laplace_histogram_uses_fixed_scale_and_postprocesses_counts_before_normalizing():
    counts = np.array([10, 0, 5, 0, 0, 8, 0, 0, 2])
    rng = Mock()
    rng.laplace.return_value = np.array([-12, 2, -1, -2, 3, -100, 0, 1, -1])
    payload = target._create_target_from_counts(counts, rng=rng)
    rng.laplace.assert_called_once_with(loc=0.0, scale=6.0, size=9)
    positive = np.array([0, 2, 4, 0, 3, 0, 0, 1, 1], dtype=float) + .001
    np.testing.assert_array_equal(payload["probabilities"]["AGE"], positive / positive.sum())
    assert payload["epsilon_marginals"] == payload["epsilon_per_histogram"] == 1 / 6
    assert payload["delta_marginals"] == 0
    assert payload["l1_sensitivity_per_histogram"] == 1
    assert payload["formal_end_to_end_dp_claimed"] is False
    assert target.validate_target(payload) == payload["probabilities"]["AGE"]
    np.testing.assert_array_equal(counts, [10, 0, 5, 0, 0, 8, 0, 0, 2])


def test_zero_counts_or_negative_noisy_counts_remain_strictly_positive():
    rng = Mock()
    rng.laplace.return_value = np.full(9, -1000.0)
    payload = target._create_target_from_counts(np.zeros(9), rng=rng)
    np.testing.assert_allclose(payload["probabilities"]["AGE"], np.full(9, 1 / 9), rtol=0, atol=1e-15)
    assert all(value > 0 for value in target.validate_target(payload))


@pytest.mark.parametrize("counts", [np.zeros(8), [-1] + [0] * 8, [.5] + [0] * 8,
                                    [float("nan")] + [0] * 8, [True] * 9])
def test_invalid_histograms_are_rejected_before_rng_construction(counts, noise):
    with pytest.raises(ValueError):
        target._create_target_from_counts(counts)
    noise[1].assert_not_called()
    noise[2].assert_not_called()


def test_production_randomness_uses_one_undisclosed_128_bit_seed(noise):
    payload = target._create_target_from_counts(np.arange(9))
    generator, seed, constructor = noise
    seed.assert_called_once_with(128)
    constructor.assert_called_once_with(seed.return_value)
    generator.laplace.assert_called_once_with(loc=0.0, scale=6.0, size=9)
    assert str(seed.return_value) not in json.dumps(payload)
    assert set(inspect.signature(target.ensure_age_target).parameters) == {
        "cache_dir", "train_age_supplier", "input_identity", "source_identity"}


def test_cache_claim_precedes_measurement_and_reuse_is_byte_identical(tmp_path, identities, noise):
    cache = tmp_path / "age_cache"
    assert target.inspect_cache(cache, *identities)["status"] == "absent"
    assert not cache.exists()

    def supply():
        assert {item.name for item in cache.iterdir()} == {"CLAIMED.json"}
        claim = json.loads((cache / "CLAIMED.json").read_text())
        assert claim["status"] == "claimed"
        assert claim["input_identity"] == identities[0]
        noise[1].assert_not_called()
        return encode(range(101))

    supplier = Mock(side_effect=supply)
    payload, receipt, created = target.ensure_age_target(cache, supplier, *identities)
    assert created == 1 and receipt["release_count"] == 1
    assert receipt["mechanism"] == target.MECHANISM
    assert receipt["input_identity"] == identities[0]
    assert receipt["source_identity"] == identities[1]
    assert receipt["config"] == target.target_config()
    assert receipt["target_sha256"] == hashlib.sha256((cache / "target.json").read_bytes()).hexdigest()
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700
    assert {item.name for item in cache.iterdir()} == target.CACHE_FILENAMES
    assert all(stat.S_IMODE(item.stat().st_mode) == 0o600 for item in cache.iterdir())
    before = snapshot(cache)
    # Reuse must not even need a callable supplier.
    reused_payload, reused_receipt, released = target.ensure_age_target(cache, None, *identities)
    assert (reused_payload, reused_receipt, released) == (payload, receipt, 0)
    assert snapshot(cache) == before
    supplier.assert_called_once()
    noise[1].assert_called_once_with(128)
    noise[0].laplace.assert_called_once()


def test_payload_and_receipt_contain_no_true_counts_row_count_raw_noise_or_seed(tmp_path, identities, noise):
    payload, receipt, _ = create_cache(tmp_path / "cache", identities)
    assert set(payload) == set(target.target_config()) | {"probabilities"}
    forbidden = {"counts", "true_counts", "train_counts", "training_rows", "n", "n_train",
                 "seed", "rng_seed", "noise", "raw_noise", "encoded_ages", "age_values"}

    def check(value):
        if isinstance(value, dict):
            assert not set(value) & forbidden
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)

    check(payload)
    check(receipt)
    assert "data_npz_sha256" not in json.dumps(payload)
    assert "schema_sha256" not in json.dumps(payload)
    assert str(noise[1].return_value) not in json.dumps((payload, receipt))


@pytest.mark.parametrize("existing", ["empty", "claimed", "missing_marker", "extra_temporary"])
def test_partial_or_ambiguous_cache_never_measures_again(tmp_path, identities, noise, existing):
    cache = tmp_path / "cache"
    if existing in {"missing_marker", "extra_temporary"}:
        create_cache(cache, identities)
        if existing == "missing_marker":
            (cache / "COMPLETED.json").unlink()
        else:
            (cache / "target.json.tmp").write_text("incomplete")
    else:
        cache.mkdir(mode=0o700)
        if existing == "claimed":
            (cache / "CLAIMED.json").write_text("{}")
    before = snapshot(cache)
    supplier = Mock(side_effect=AssertionError("Partial cache must not measure"))
    with pytest.raises(ValueError, match="incomplete or has unexpected files"):
        target.ensure_age_target(cache, supplier, *identities)
    supplier.assert_not_called()
    assert snapshot(cache) == before


@pytest.mark.parametrize("failure", ["supplier", "target_write"])
def test_failed_creation_leaves_blocking_claim_without_retry(tmp_path, identities, noise, monkeypatch, failure):
    cache = tmp_path / "cache"
    supplier = Mock(return_value=encode(range(101)))
    if failure == "supplier":
        supplier.side_effect = RuntimeError("simulated supplier failure")
    else:
        original_write = target._atomic_exclusive_json

        def fail_target_write(path, value):
            if path.name == "target.json":
                raise RuntimeError("simulated write failure")
            return original_write(path, value)

        monkeypatch.setattr(target, "_atomic_exclusive_json", fail_target_write)
    with pytest.raises(RuntimeError, match="simulated"):
        target.ensure_age_target(cache, supplier, *identities)
    assert {item.name for item in cache.iterdir()} == {"CLAIMED.json"}
    before = snapshot(cache)
    with pytest.raises(ValueError, match="incomplete"):
        target.ensure_age_target(cache, supplier, *identities)
    supplier.assert_called_once()
    assert noise[0].laplace.call_count == (failure == "target_write")
    assert snapshot(cache) == before


def test_two_callers_cannot_measure_the_same_claim_twice(tmp_path, identities, noise):
    cache = tmp_path / "cache"
    entered, finish = Event(), Event()

    def supply():
        entered.set()
        assert finish.wait(timeout=5)
        return encode(range(101))

    first_supplier, second_supplier = Mock(side_effect=supply), Mock()
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(target.ensure_age_target, cache, first_supplier, *identities)
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(ValueError, match="incomplete"):
                target.ensure_age_target(cache, second_supplier, *identities)
        finally:
            finish.set()
        assert first.result(timeout=5)[2] == 1
    first_supplier.assert_called_once()
    second_supplier.assert_not_called()
    noise[0].laplace.assert_called_once()


@pytest.mark.parametrize("changed_file", ["target.json", "receipt.json", "CLAIMED.json", "COMPLETED.json"])
def test_modified_cache_objects_fail_without_overwriting_or_releasing(tmp_path, identities, noise, changed_file):
    cache = tmp_path / "cache"
    create_cache(cache, identities)
    path = cache / changed_file
    value = json.loads(path.read_text())
    if changed_file == "target.json":
        value["probabilities"]["AGE"][0] += .001
        value["probabilities"]["AGE"][1] -= .001
    elif changed_file == "receipt.json":
        value["release_count"] = 2
    elif changed_file == "CLAIMED.json":
        value["config"]["target_edges_years"][6] = 65
    else:
        value["files_sha256"]["target.json"] = "0" * 64
    path.write_text(json.dumps(value))
    before = snapshot(cache)
    supplier = Mock()
    with pytest.raises(ValueError):
        target.ensure_age_target(cache, supplier, *identities)
    supplier.assert_not_called()
    assert snapshot(cache) == before
    noise[0].laplace.assert_called_once()


def test_duplicate_json_keys_and_extra_payload_fields_are_rejected(tmp_path, identities, noise):
    cache = tmp_path / "cache"
    payload, _, _ = create_cache(cache, identities)
    altered = copy.deepcopy(payload)
    altered["training_rows"] = 101
    with pytest.raises(ValueError, match="fields differ"):
        target.validate_target(altered)
    path = cache / "receipt.json"
    text = path.read_text()
    path.write_text('{"status":"complete",' + text.lstrip()[1:])
    with pytest.raises(ValueError, match="Duplicate JSON"):
        target.inspect_cache(cache, *identities)


@pytest.mark.parametrize("which", ["input", "source"])
def test_input_or_source_identity_change_does_not_release_again(tmp_path, identities, noise, which):
    cache = tmp_path / "cache"
    create_cache(cache, identities)
    inputs, source = copy.deepcopy(identities)
    if which == "input":
        inputs["data_npz_sha256"] = "0" * 64
    else:
        source["age_target_module_sha256"] = "0" * 64
    before = snapshot(cache)
    supplier = Mock()
    with pytest.raises(ValueError, match="identity differs"):
        target.ensure_age_target(cache, supplier, inputs, source)
    supplier.assert_not_called()
    assert snapshot(cache) == before
    noise[0].laplace.assert_called_once()


def test_unsafe_cache_permissions_and_symlinks_are_rejected(tmp_path, identities, noise):
    cache = tmp_path / "cache"
    create_cache(cache, identities)
    cache.chmod(0o755)
    with pytest.raises(ValueError, match="0700"):
        target.inspect_cache(cache, *identities)
    cache.chmod(0o700)
    (cache / "target.json").chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        target.inspect_cache(cache, *identities)
    (cache / "target.json").chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(cache, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        target.inspect_cache(link, *identities)


def test_atomic_publication_never_replaces_an_existing_file(tmp_path):
    destination = tmp_path / "target.json"
    destination.write_bytes(b"existing release")
    with pytest.raises(FileExistsError):
        target._atomic_exclusive_json(destination, {"new": "must fail"})
    assert destination.read_bytes() == b"existing release"


def test_import_inspection_and_reuse_are_stdlib_only_and_read_only(tmp_path, identities, noise):
    cache = tmp_path / "cache"
    create_cache(cache, identities)
    before = snapshot(cache)
    code = r'''
import builtins, json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy', 'torch', 'pandas', 'scipy'}:
        raise AssertionError('Numerical import during preflight/reuse: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
original_open = os.open
def read_only_open(path, flags, *args, **kwargs):
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        raise AssertionError('Write during preflight/reuse')
    return original_open(path, flags, *args, **kwargs)
os.open = read_only_open
import prototype2_age_target as target
inputs = json.loads(sys.argv[3])
source = target.current_source_identity()
assert target.inspect_cache(Path(sys.argv[2]).with_name('absent'), inputs, source)['status'] == 'absent'
state = target.inspect_cache(sys.argv[2], inputs, source)
assert state['status'] == 'complete'
def forbidden_supplier():
    raise AssertionError('TRAIN supplier called during reuse')
assert target.ensure_age_target(sys.argv[2], forbidden_supplier, inputs, source)[2] == 0
assert not any(name in sys.modules for name in ['numpy','torch','pandas','scipy'])
print('stdlib-only read-only cache checks passed')
'''
    result = subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPTS), str(cache),
                             json.dumps(identities[0])], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "stdlib-only read-only cache checks passed" in result.stdout
    assert snapshot(cache) == before
    assert not cache.with_name("absent").exists()
