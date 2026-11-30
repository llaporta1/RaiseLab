#!/usr/bin/env python3
"""Experimental AGE density-ratio guidance for the immutable historical B model.

Only the standard library is imported at module import time. Numerical imports
are deferred until an active guidance context or numerical helper is called.
The strength-zero context is a literal no-op, including for RNG and hooks.

This module never reads TRAIN, measures a private target, changes the checkpoint,
or clips generated ages. It changes the denoiser's AGE prediction during native
Euler and Heun evaluations. See docs/prototype2_age_guidance_method.md.
"""
from __future__ import annotations

from contextlib import contextmanager
import math


AGE_TARGET_EDGES = (0, 18, 25, 35, 45, 55, 66, 75, 85, 101)
AGE_ENCODING_CENTER = 50.0
AGE_ENCODING_SCALE = 50.0
AGE_BANDWIDTH_YEARS = 5.0
AGE_ADJUSTMENT_CAP_YEARS = 10.0
AGE_BANDWIDTH_ENCODED = AGE_BANDWIDTH_YEARS / AGE_ENCODING_SCALE
AGE_ADJUSTMENT_CAP_ENCODED = AGE_ADJUSTMENT_CAP_YEARS / AGE_ENCODING_SCALE
REFERENCE_COUNT = 4096
METHOD_ID = "age_noisy_density_ratio_v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _strength(value):
    _require(not isinstance(value, (bool, str, bytes)), "AGE strength must be numeric")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("AGE strength must be a scalar number") from exc
    _require(math.isfinite(value) and value >= 0, "AGE strength must be finite and nonnegative")
    return value


def method_config():
    """Return the fixed, public method specification for manifests."""
    return {
        "method_id": METHOD_ID,
        "target_edges_years": list(AGE_TARGET_EDGES),
        "target_band_count": len(AGE_TARGET_EDGES) - 1,
        "target_basis_years": list(range(101)),
        "target_within_band_rule": "uniform probability over integer ages in each band",
        "age_encoding": "(age_years - 50) / 50",
        "bandwidth_years": AGE_BANDWIDTH_YEARS,
        "bandwidth_encoded": AGE_BANDWIDTH_ENCODED,
        "adjustment_cap_years": AGE_ADJUSTMENT_CAP_YEARS,
        "adjustment_cap_encoded": AGE_ADJUSTMENT_CAP_ENCODED,
        "reference_count": REFERENCE_COUNT,
        "reference_rule": "equal-weight KDE of all frozen-B reference AGE values; retain tails",
        "score_evaluation_point": "current noisy encoded AGE and actual numerical sigma",
        "numeric_hook": "denoiser output at both native Euler and Heun evaluations",
        "generated_age_clipping": False,
        "marginal_matching_guarantee": False,
    }


def public_fixture_probabilities():
    """A public smoke-test target: uniform mass over integer ages 0 through 100."""
    return [(right - left) / 101.0
            for left, right in zip(AGE_TARGET_EDGES[:-1], AGE_TARGET_EDGES[1:])]


def _target_probabilities(target_probabilities):
    try:
        values = list(target_probabilities)
    except TypeError as exc:
        raise ValueError("AGE target must contain nine probabilities") from exc
    _require(len(values) == len(AGE_TARGET_EDGES) - 1,
             "AGE target must contain exactly nine probabilities")
    probabilities = []
    for value in values:
        _require(not isinstance(value, (bool, str, bytes)), "AGE probabilities must be numeric")
        _require(not hasattr(value, "ndim") or value.ndim == 0,
                 "AGE probabilities must be scalar numbers")
        try:
            probability = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("AGE probabilities must be scalar numbers") from exc
        _require(math.isfinite(probability) and probability > 0,
                 "AGE probabilities must be finite and strictly positive")
        probabilities.append(probability)
    _require(math.isclose(math.fsum(probabilities), 1.0, rel_tol=0, abs_tol=1e-12),
             "AGE probabilities must sum to one")
    return tuple(probabilities)


def target_components(target_probabilities):
    """Expand nine private band probabilities using only fixed public metadata.

    This is post-processing, not a new count query. Return encoded Gaussian
    centers and their weights as tuples. Age 65 belongs to [55, 66); no output
    ages are rounded, rebinned, or clamped by this expansion.
    """
    probabilities = _target_probabilities(target_probabilities)
    centers, weights = [], []
    for probability, left, right in zip(probabilities, AGE_TARGET_EDGES[:-1], AGE_TARGET_EDGES[1:]):
        ages = range(left, right)
        for age in ages:
            centers.append((age - AGE_ENCODING_CENTER) / AGE_ENCODING_SCALE)
            weights.append(probability / len(ages))
    _require(len(centers) == 101 and centers[0] == -1.0 and centers[-1] == 1.0,
             "Public AGE target basis differs")
    return tuple(centers), tuple(weights)


def target_band_l1(encoded_ages, target_probabilities):
    """L1 to the new AGE target with explicit underflow/overflow cells.

    Decode continuously, without rounding/clipping/dropping any generated age.
    Compare eleven empirical cells (<0, nine target bands, >=101) against
    [0, *target_probabilities, 0]. Ages strictly between100 and101 belong to
    the final target band; the independent validity diagnostic still flags
    them as outside0–100. This target-fit metric is distinct from the existing
    holdout AGE L1 whose fixed middle boundary is65 rather than66.
    """
    import numpy as np

    probabilities = _target_probabilities(target_probabilities)
    encoded = np.asarray(encoded_ages, dtype=np.float64)
    _require(encoded.ndim == 1 and encoded.size > 0 and bool(np.isfinite(encoded).all()),
             "AGE target-fit input must be a nonempty finite vector")
    with np.errstate(over="ignore", invalid="ignore"):
        years = encoded * AGE_ENCODING_SCALE + AGE_ENCODING_CENTER
    _require(bool(np.isfinite(years).all()), "Decoded AGE target-fit input must be finite")
    codes = np.searchsorted(np.asarray(AGE_TARGET_EDGES, dtype=np.float64), years, side="right")
    counts = np.bincount(codes, minlength=len(AGE_TARGET_EDGES) + 1)
    _require(int(counts.sum()) == encoded.size, "AGE target-fit histogram lost rows")
    empirical = counts.astype(np.float64) / encoded.size
    retained_target = np.asarray((0.0, *probabilities, 0.0), dtype=np.float64)
    result = float(np.abs(empirical - retained_target).sum())
    _require(math.isfinite(result) and 0 <= result <= 2 + 2e-12,
             "AGE target-fit L1 is outside its probability-distance range")
    return result


def _posterior_mean(x64, sigma64, centers64, log_weights64):
    """Gaussian-mixture posterior mean, with stable float64 softmax weights."""
    import torch

    variance = sigma64.square() + AGE_BANDWIDTH_ENCODED ** 2
    log_mass = log_weights64.unsqueeze(0) - (x64 - centers64.unsqueeze(0)).square() / (2 * variance)
    posterior = torch.softmax(log_mass, dim=1)
    return (posterior * centers64.unsqueeze(0)).sum(dim=1, keepdim=True)


def _prepared_adjustment(x64, sigma64, target_centers64, target_log_weights64,
                         reference64, reference_log_weights64, strength):
    mean_target = _posterior_mean(x64, sigma64, target_centers64, target_log_weights64)
    mean_reference = _posterior_mean(x64, sigma64, reference64, reference_log_weights64)
    variance = sigma64.square() + AGE_BANDWIDTH_ENCODED ** 2
    raw = strength * (sigma64.square() / variance) * (mean_target - mean_reference)
    clipped = raw.clamp(min=-AGE_ADJUSTMENT_CAP_ENCODED,
                        max=AGE_ADJUSTMENT_CAP_ENCODED)
    return clipped, raw


def age_density_adjustment(noisy_ages, sigma, target_centers, target_weights,
                           reference_ages, strength=1.0):
    """Evaluate the public numerical field; return (capped, uncapped) float64.

    This helper permits any nonempty reference size for public mathematical
    fixtures. The production context separately requires exactly 4096 values.
    Sigma zero is defined here by the continuous limit (zero adjustment); the
    sampler hook requires strictly positive sigma at each denoiser evaluation.
    """
    import torch

    strength = _strength(strength)
    _require(isinstance(noisy_ages, torch.Tensor) and noisy_ages.ndim == 2
             and noisy_ages.shape[1] == 1 and noisy_ages.shape[0] > 0,
             "Noisy AGE must have shape (batch, 1)")
    device = noisy_ages.device
    x64 = noisy_ages.to(dtype=torch.float64)
    sigma64 = torch.as_tensor(sigma, device=device, dtype=torch.float64)
    centers64 = torch.as_tensor(target_centers, device=device, dtype=torch.float64)
    weights64 = torch.as_tensor(target_weights, device=device, dtype=torch.float64)
    reference64 = torch.as_tensor(reference_ages, device=device, dtype=torch.float64)
    _require(sigma64.shape == x64.shape, "AGE sigma must have shape (batch, 1)")
    _require(centers64.ndim == weights64.ndim == reference64.ndim == 1
             and centers64.numel() == weights64.numel() and centers64.numel() > 0
             and reference64.numel() > 0, "AGE density components must be nonempty vectors")
    _require(all(bool(torch.isfinite(value).all()) for value in
                 (x64, sigma64, centers64, weights64, reference64)),
             "AGE density inputs must be finite")
    _require(bool((sigma64 >= 0).all()) and bool((weights64 > 0).all()),
             "AGE sigma must be nonnegative and weights positive")
    _require(math.isclose(float(weights64.sum()), 1.0, rel_tol=0, abs_tol=1e-12),
             "AGE component weights must sum to one")
    if strength == 0:
        zero = torch.zeros_like(x64)
        return zero, zero
    reference_logs = torch.full_like(reference64, -math.log(reference64.numel()))
    delta, raw = _prepared_adjustment(x64, sigma64, centers64, weights64.log(),
                                      reference64, reference_logs, strength)
    _require(bool(torch.isfinite(raw).all()) and bool(torch.isfinite(delta).all()),
             "Nonfinite AGE adjustment; no filtering, clamping of ages, or retry")
    return delta, raw


@contextmanager
def guided_age_sampling(model, target_probabilities=None, reference_ages=None, strength=1.0):
    """Temporarily guide numeric AGE predictions during native diffusion.

    Strength zero bypasses every numerical import, model access, and density
    operation. The active path leaves categorical raw_logits untouched. Future
    categorical states can still change through the joint model's AGE inputs.
    """
    strength = _strength(strength)
    audit = {
        "method_id": METHOD_ID,
        "active": strength != 0,
        "strength": strength,
        "hook_calls": 0,
        "prediction_count": 0,
        "nonzero_adjustment_count": 0,
        "clipped_adjustment_count": 0,
        "max_abs_adjustment_encoded": 0.0,
        "max_abs_raw_adjustment_encoded": 0.0,
        "min_sigma_encoded": None,
        "max_sigma_encoded": None,
        "raw_logits_preserved": True,
        "hook_registered": False,
        "hook_removed": True,
    }
    if strength == 0:
        yield audit
        return

    import numpy as np
    import torch

    centers, weights = target_components(target_probabilities)
    reference = np.asarray(reference_ages, dtype=np.float64)
    _require(reference.shape == (REFERENCE_COUNT,) and bool(np.isfinite(reference).all()),
             "AGE reference must contain exactly 4096 finite encoded ages")
    # Copy once so a caller cannot alter the density during the context.
    reference = reference.copy()
    _require(getattr(model, "num_numerical_features", None) == 1,
             "AGE guidance requires exactly one numeric feature (AGE)")
    _require(getattr(model, "y_only_model", None) is None,
             "AGE pilot does not support an additional classifier-free guidance model")
    denoiser = getattr(model, "_denoise_fn", None)
    _require(isinstance(denoiser, torch.nn.Module), "AGE guidance requires the native torch denoiser")
    _require(not any(getattr(hook, "_raise_age_guidance_hook", False)
                     for hook in denoiser._forward_hooks.values()),
             "Nested active AGE guidance contexts are not allowed")
    hook_maps = [name for name in ("_forward_hooks", "_forward_hooks_with_kwargs",
                                   "_forward_hooks_always_called") if hasattr(denoiser, name)]
    original_hooks = {name: list(getattr(denoiser, name).items()) for name in hook_maps}
    prepared = {}

    def apply_age(_module, args, kwargs, output):
        _require(len(args) >= 1 and isinstance(args[0], torch.Tensor),
                 "AGE hook requires the noisy numeric input")
        noisy = args[0]
        # Native historical calls use the keyword; the denoiser's declared
        # fourth positional argument is the same sigma and is accepted too.
        sigma = kwargs.get("sigma") if "sigma" in kwargs else (args[3] if len(args) >= 4 else None)
        _require(noisy.ndim == 2 and noisy.shape[1] == 1 and noisy.shape[0] > 0
                 and noisy.is_floating_point(),
                 "AGE denoiser input must have shape (batch, 1)")
        _require(isinstance(sigma, torch.Tensor) and sigma.shape == noisy.shape
                 and sigma.device == noisy.device,
                 "AGE denoiser sigma must have shape (batch, 1) on the input device")
        _require(isinstance(output, tuple) and len(output) == 2,
                 "AGE denoiser must return (denoised, raw_logits)")
        denoised, raw_logits = output
        _require(isinstance(denoised, torch.Tensor) and denoised.shape == noisy.shape
                 and denoised.device == noisy.device and denoised.is_floating_point(),
                 "AGE denoised prediction has an unexpected shape, device, or dtype")
        _require(bool(torch.isfinite(noisy).all()) and bool(torch.isfinite(sigma).all())
                 and bool((sigma > 0).all()) and bool(torch.isfinite(denoised).all()),
                 "AGE denoiser inputs must be finite and sigma strictly positive")
        key = str(noisy.device)
        if key not in prepared:
            prepared[key] = (
                torch.tensor(centers, device=noisy.device, dtype=torch.float64),
                torch.tensor(weights, device=noisy.device, dtype=torch.float64).log(),
                torch.tensor(reference, device=noisy.device, dtype=torch.float64),
                torch.full((REFERENCE_COUNT,), -math.log(REFERENCE_COUNT),
                           device=noisy.device, dtype=torch.float64),
            )
        with torch.no_grad():
            delta, raw = _prepared_adjustment(noisy.to(torch.float64), sigma.to(torch.float64),
                                              *prepared[key], strength)
            _require(bool(torch.isfinite(raw).all()) and bool(torch.isfinite(delta).all()),
                     "Nonfinite AGE adjustment; retain failure without filtering or retry")
            adjusted = denoised + delta.to(dtype=denoised.dtype)
            _require(bool(torch.isfinite(adjusted).all()), "Nonfinite AGE denoised prediction")
            audit["hook_calls"] += 1
            audit["prediction_count"] += noisy.shape[0]
            audit["nonzero_adjustment_count"] += int((delta != 0).sum())
            audit["clipped_adjustment_count"] += int((raw.abs() > AGE_ADJUSTMENT_CAP_ENCODED).sum())
            audit["max_abs_adjustment_encoded"] = max(audit["max_abs_adjustment_encoded"],
                                                       float(delta.abs().max()))
            audit["max_abs_raw_adjustment_encoded"] = max(audit["max_abs_raw_adjustment_encoded"],
                                                           float(raw.abs().max()))
            minimum, maximum = float(sigma.min()), float(sigma.max())
            audit["min_sigma_encoded"] = minimum if audit["min_sigma_encoded"] is None else min(
                audit["min_sigma_encoded"], minimum)
            audit["max_sigma_encoded"] = maximum if audit["max_sigma_encoded"] is None else max(
                audit["max_sigma_encoded"], maximum)
        return adjusted, raw_logits

    apply_age._raise_age_guidance_hook = True
    handle = denoiser.register_forward_hook(apply_age, with_kwargs=True)
    audit["hook_registered"] = True
    audit["hook_removed"] = False
    try:
        yield audit
    finally:
        handle.remove()
        _require(all(list(getattr(denoiser, name).items()) == original_hooks[name] for name in hook_maps),
                 "AGE context failed to restore the original denoiser hooks")
        audit["hook_removed"] = True
