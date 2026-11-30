"""Public-only checks of AGE mathematics and native-style hook integration.

Torch is a required dependency for this file: these checks must not silently
skip when the numeric guidance implementation cannot be exercised. No private
records, checkpoint, cached private target, or GPU is used.
"""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prototype2_age_guidance as age
from prototype2_guidance_core import guided_sampling


@pytest.fixture(scope="module", autouse=True)
def limited_cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


class PublicDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(.125), requires_grad=False)
        self.calls = []

    def forward(self, x, x_cat, timestep, sigma):
        denoised = .25 * x + .1 * sigma + self.anchor
        logits = torch.cat((x, -x, torch.full_like(x, -2.0)), dim=1)
        self.calls.append((x.detach().clone(), sigma.detach().clone(),
                           denoised.detach().clone(), logits))
        return denoised, logits


class PublicModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_numerical_features = 1
        self.y_only_model = None
        self._denoise_fn = PublicDenoiser()
        self.num_classes = np.array([2], dtype=np.int64)
        self.mask_index = torch.tensor([2])

    def _subs_parameterization(self, logits, states):
        return logits


@pytest.fixture
def model():
    return PublicModel().eval()


@pytest.fixture
def target():
    return age.public_fixture_probabilities()


@pytest.fixture
def reference():
    # Public synthetic fixture with out-of-domain tails; these must be retained.
    return np.linspace(-2.4, 1.5, age.REFERENCE_COUNT, dtype=np.float64)


def native_two_stage_step(model, initial):
    """Native Euler + Heun order, including a public stochastic churn draw."""
    x_hat = initial + .05 * torch.randn_like(initial)
    sigma_hat = torch.ones_like(x_hat)
    sigma_next = torch.full_like(x_hat, .4)
    categorical = torch.full_like(x_hat, 2, dtype=torch.long)
    denoised, logits = model._denoise_fn(x_hat.float(), categorical,
                                        torch.ones(len(x_hat)), sigma=sigma_hat)
    d_cur = (x_hat - denoised) / sigma_hat
    next_x = x_hat + (sigma_next - sigma_hat) * d_cur
    model._subs_parameterization(logits, categorical)
    denoised_next, _ = model._denoise_fn(next_x.float(), categorical,
                                        torch.zeros(len(x_hat)), sigma=sigma_next)
    d_prime = (next_x - denoised_next) / sigma_next
    return x_hat + (sigma_next - sigma_hat) * (.5 * d_cur + .5 * d_prime)


def mixture_logpdf(x, sigma, centers, weights):
    """Independent NumPy log-density for finite-difference checks."""
    variance = sigma ** 2 + age.AGE_BANDWIDTH_ENCODED ** 2
    log_mass = np.log(weights)[None, :] - (x[:, None] - centers[None, :]) ** 2 / (2 * variance)
    maximum = log_mass.max(axis=1)
    return maximum + np.log(np.exp(log_mass - maximum[:, None]).sum(axis=1)) \
        - .5 * math.log(2 * math.pi * variance)


def test_module_and_zero_context_are_stdlib_only():
    code = f"""
import importlib.abc, importlib.util, random, sys
class RejectNumerical(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'numpy'):
            raise AssertionError('numerical import during zero AGE context: ' + fullname)
sys.meta_path.insert(0, RejectNumerical())
spec = importlib.util.spec_from_file_location('age_check', {str(SCRIPTS / 'prototype2_age_guidance.py')!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
before = random.getstate()
with module.guided_age_sampling(object(), object(), object(), strength=0) as audit:
    assert not audit['active'] and audit['hook_calls'] == 0
assert audit['hook_removed'] and not audit['hook_registered']
assert random.getstate() == before
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-I", "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_public_bins_and_target_expansion_are_fixed():
    assert age.AGE_TARGET_EDGES == (0, 18, 25, 35, 45, 55, 66, 75, 85, 101)
    centers, weights = age.target_components(age.public_fixture_probabilities())
    np.testing.assert_allclose(np.asarray(centers) * 50 + 50, np.arange(101), atol=1e-14, rtol=0)
    np.testing.assert_allclose(weights, np.full(101, 1 / 101), atol=1e-16, rtol=0)
    probabilities = np.arange(1, 10, dtype=float)
    probabilities /= probabilities.sum()
    centers, weights = age.target_components(probabilities)
    assert weights[65] == probabilities[5] / 11
    assert weights[66] == probabilities[6] / 9
    for probability, left, right in zip(probabilities, age.AGE_TARGET_EDGES[:-1], age.AGE_TARGET_EDGES[1:]):
        assert math.isclose(sum(weights[left:right]), probability, rel_tol=0, abs_tol=1e-15)
    json.dumps(age.method_config(), allow_nan=False)


def test_age_target_l1_matches_public_histogram_and_retains_explicit_tails():
    target = age.public_fixture_probabilities()
    encoded = (np.arange(101, dtype=float) - 50) / 50
    assert age.target_band_l1(encoded, target) == 0.0
    assert age.target_band_l1(np.array([(-1 - 50) / 50, (101 - 50) / 50]), target) == 2.0
    ages = np.array([-1., 0., 100.5, 101.])
    empirical = np.zeros(11)
    empirical[[0, 1, 9, 10]] = .25
    expected = float(np.abs(empirical - np.asarray([0., *target, 0.])).sum())
    assert age.target_band_l1((ages - 50) / 50, target) == expected


def test_age_target_l1_has_66_boundary_without_rounding_and_separate_validity_range():
    target = [.01] * 9
    target[5] = .92
    for years in (65., 65.8):
        assert age.target_band_l1(np.array([(years - 50) / 50]), target) == pytest.approx(.16)
    assert age.target_band_l1(np.array([(66. - 50) / 50]), target) == pytest.approx(1.98)
    target = [.01] * 9
    target[-1] = .92
    # 100.5 is invalid AGE, but remains in [85,101) for this fixed query.
    assert age.target_band_l1(np.array([(100.5 - 50) / 50]), target) == pytest.approx(.16)
    assert age.target_band_l1(np.array([(101. - 50) / 50]), target) == 2.0


@pytest.mark.parametrize("bad_ages", [[], [[0.]], [math.nan], [math.inf], [1e308]])
def test_age_target_l1_rejects_invalid_input_without_filtering(bad_ages):
    with pytest.raises(ValueError, match="finite vector|must be finite"):
        age.target_band_l1(bad_ages, age.public_fixture_probabilities())


@pytest.mark.parametrize("sigma", [.002, .01, .1, 1., 10., 80.])
def test_uncapped_field_matches_density_ratio_finite_difference(sigma):
    q_centers = np.array([-.6, -.2, .2, .6])
    q_weights = np.array([.1, .2, .4, .3])
    reference = np.array([-2., -.4, 0., .8, 2.])
    x = np.linspace(-2.5, 2.5, 41)
    _, raw = age.age_density_adjustment(torch.tensor(x[:, None]), torch.full((len(x), 1), sigma, dtype=torch.float64),
                                        q_centers, q_weights, reference)
    step = 1e-6
    def ratio_log(values):
        return mixture_logpdf(values, sigma, q_centers, q_weights) \
            - mixture_logpdf(values, sigma, reference, np.full(len(reference), 1 / len(reference)))
    finite_difference_score = (ratio_log(x + step) - ratio_log(x - step)) / (2 * step)
    np.testing.assert_allclose(raw.numpy()[:, 0] / sigma ** 2, finite_difference_score, atol=1e-6, rtol=1e-5)


def test_identical_density_zero_sigma_and_opposite_shifts():
    x = torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64)
    for sigma in (0., .002, .1, 1., 80.):
        levels = torch.full_like(x, sigma)
        centers = np.array([-.6, 0., .4])
        zeros, raw = age.age_density_adjustment(x, levels, centers, np.full(3, 1 / 3), centers)
        assert torch.equal(zeros, torch.zeros_like(x)) and torch.equal(raw, torch.zeros_like(x))
        if sigma == 0:
            delta, raw = age.age_density_adjustment(x, levels, [.4], [1.], [0.])
            assert torch.equal(delta, torch.zeros_like(x)) and torch.equal(raw, torch.zeros_like(x))
        else:
            positive, _ = age.age_density_adjustment(x, levels, [.4], [1.], [0.])
            negative, _ = age.age_density_adjustment(x, levels, [-.4], [1.], [0.])
            assert torch.all(positive > 0) and torch.all(negative < 0)
            assert torch.equal(positive, -negative)


def test_cap_extreme_noisy_values_and_reference_tails():
    x = torch.tensor([[-1e5], [0.], [1e5]], dtype=torch.float64)
    for sigma in (.002, .1, 1., 80.):
        delta, raw = age.age_density_adjustment(x, torch.full_like(x, sigma), [0.], [1.], [-2., 2.])
        assert torch.isfinite(raw).all() and torch.isfinite(delta).all()
        assert float(delta.abs().max()) <= age.AGE_ADJUSTMENT_CAP_ENCODED
    delta, raw = age.age_density_adjustment(torch.zeros((1, 1)), torch.ones((1, 1)), [0.], [1.], [3.])
    assert float(raw) < -2.0  # Reference age 200 was retained, not clamped to 100.
    assert float(delta) == -.2


@pytest.mark.parametrize("bad", [[1 / 8] * 8, [0.] + [1 / 8] * 8,
                                 [math.nan] + [1 / 8] * 8, [1.] * 9,
                                 np.ones((9, 1)) / 9])
def test_invalid_targets_rejected(bad):
    with pytest.raises(ValueError):
        age.target_components(bad)


def test_hook_changes_both_stages_preserves_logits_inputs_dtype_rng_and_weights(model, target, reference):
    before_weights = {key: value.clone() for key, value in model.state_dict().items()}
    before_flags = [parameter.requires_grad for parameter in model.parameters()]
    before_reference = reference.copy()
    before_target = list(target)
    initial = torch.tensor([[-.5], [.5]], dtype=torch.float32)
    torch.manual_seed(937)
    baseline = native_two_stage_step(model, initial)
    baseline_rng = torch.get_rng_state().clone()
    model._denoise_fn.calls.clear()
    torch.manual_seed(937)
    with age.guided_age_sampling(model, target, reference) as audit:
        guided = native_two_stage_step(model, initial)
        guided_rng = torch.get_rng_state().clone()
    assert audit["hook_calls"] == 2 and audit["prediction_count"] == 4
    assert audit["nonzero_adjustment_count"] > 0
    assert audit["hook_registered"] and audit["hook_removed"]
    assert audit["min_sigma_encoded"] == float(torch.tensor(.4))
    assert audit["max_sigma_encoded"] == 1.0
    assert not torch.equal(guided, baseline)
    assert guided.dtype == baseline.dtype == initial.dtype
    assert torch.equal(guided_rng, baseline_rng)
    assert len(model._denoise_fn.calls) == 2
    assert not model._denoise_fn._forward_hooks
    assert model.training is False
    assert [parameter.requires_grad for parameter in model.parameters()] == before_flags
    for key, value in model.state_dict().items():
        assert torch.equal(value, before_weights[key])
    np.testing.assert_array_equal(reference, before_reference)
    assert target == before_target
    json.dumps(audit, allow_nan=False)
    # Direct output identity proves no change to categorical raw_logits.
    with age.guided_age_sampling(model, target, reference):
        noisy = torch.tensor([[2.5]], dtype=torch.float32)
        noisy_before = noisy.clone()
        sigma = torch.ones_like(noisy)
        numeric, logits = model._denoise_fn(noisy, torch.tensor([[2]]), torch.zeros(1), sigma=sigma)
        assert logits is model._denoise_fn.calls[-1][3]
        assert torch.equal(noisy, noisy_before)
        assert numeric.dtype == torch.float32


@pytest.mark.parametrize("categorical_active", [False, True])
def test_zero_age_context_has_exact_sample_and_rng_replay_with_or_without_categories(model, categorical_active):
    offsets = [np.array([.7, -.2])] if categorical_active else None
    initial = torch.tensor([[-.6], [.4]], dtype=torch.float32)
    torch.manual_seed(837)
    with guided_sampling(model, offsets):
        baseline = native_two_stage_step(model, initial)
    baseline_rng = torch.get_rng_state().clone()
    torch.manual_seed(837)
    with age.guided_age_sampling(model, None, None, strength=0) as audit:
        with guided_sampling(model, offsets):
            replay = native_two_stage_step(model, initial)
    assert torch.equal(replay, baseline)
    assert torch.equal(torch.get_rng_state(), baseline_rng)
    assert audit["hook_calls"] == 0 and not audit["hook_registered"]
    assert not model._denoise_fn._forward_hooks
    assert "_subs_parameterization" not in vars(model)


def test_active_age_composes_with_existing_categorical_hook(model, target, reference):
    states = torch.tensor([[2], [2]])
    x = torch.tensor([[-.6], [.4]])
    with age.guided_age_sampling(model, target, reference) as numeric_audit:
        with guided_sampling(model, [np.array([.7, -.2])]) as categorical_audit:
            numeric, logits = model._denoise_fn(x, states, torch.zeros(2), sigma=torch.ones_like(x))
            original_logits = logits.clone()
            changed_logits = model._subs_parameterization(logits, states)
            torch.testing.assert_close(changed_logits[:, :2] - logits[:, :2],
                                       torch.tensor([[.7, -.2], [.7, -.2]]))
            assert torch.equal(changed_logits[:, 2], logits[:, 2])
            assert torch.equal(logits, original_logits)
            assert logits is model._denoise_fn.calls[-1][3]
    assert numeric_audit["hook_calls"] == categorical_audit["hook_calls"] == 1
    assert numeric_audit["hook_removed"] and "_subs_parameterization" not in vars(model)


def test_keyword_and_positional_sigma_produce_identical_adjustments(model, target, reference):
    noisy = torch.tensor([[-.6], [.4]])
    states = torch.tensor([[2], [2]])
    timestep = torch.ones(2)
    sigma = torch.full_like(noisy, .35)
    before_rng = torch.get_rng_state().clone()
    with age.guided_age_sampling(model, target, reference) as audit:
        keyword_numeric, keyword_logits = model._denoise_fn(noisy, states, timestep, sigma=sigma)
        assert keyword_logits is model._denoise_fn.calls[-1][3]
        positional_numeric, positional_logits = model._denoise_fn(noisy, states, timestep, sigma)
        assert positional_logits is model._denoise_fn.calls[-1][3]
    assert torch.equal(keyword_numeric, positional_numeric)
    assert torch.equal(keyword_logits, positional_logits)
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert audit["hook_calls"] == 2 and audit["hook_removed"]


def test_exception_restores_preexisting_hooks_and_rejects_nested_active_context(model, target, reference):
    def existing(_module, _args, output):
        return output
    existing_handle = model._denoise_fn.register_forward_hook(existing)
    original = dict(model._denoise_fn._forward_hooks)
    try:
        with pytest.raises(RuntimeError, match="intentional"):
            with age.guided_age_sampling(model, target, reference) as audit:
                with pytest.raises(ValueError, match="Nested"):
                    with age.guided_age_sampling(model, target, reference):
                        pass
                raise RuntimeError("intentional")
        assert audit["hook_removed"]
        assert dict(model._denoise_fn._forward_hooks) == original
    finally:
        existing_handle.remove()


@pytest.mark.parametrize("bad_sigma", [torch.zeros((2, 1)), torch.full((2, 1), math.nan),
                                      torch.ones(2), torch.full((2, 1), -.1)])
def test_invalid_native_sigma_fails_and_restores(model, target, reference, bad_sigma):
    with pytest.raises(ValueError, match="sigma"):
        with age.guided_age_sampling(model, target, reference) as audit:
            model._denoise_fn(torch.ones((2, 1)), torch.ones((2, 1)), torch.ones(2), sigma=bad_sigma)
    assert audit["hook_removed"] and audit["hook_calls"] == 0
    assert not model._denoise_fn._forward_hooks


@pytest.mark.parametrize("bad_reference", [np.zeros(4095), np.zeros((4096, 1)),
                                          np.full(4096, math.inf)])
def test_reference_shape_and_finiteness_checked_before_hook(model, target, bad_reference):
    with pytest.raises(ValueError, match="4096"):
        with age.guided_age_sampling(model, target, bad_reference):
            pass
    assert not model._denoise_fn._forward_hooks


def test_one_numeric_feature_and_no_classifier_free_model_required(model, target, reference):
    model.num_numerical_features = 2
    with pytest.raises(ValueError, match="exactly one"):
        with age.guided_age_sampling(model, target, reference):
            pass
    model.num_numerical_features = 1
    model.y_only_model = torch.nn.Identity()
    with pytest.raises(ValueError, match="classifier-free"):
        with age.guided_age_sampling(model, target, reference):
            pass
    assert not model._denoise_fn._forward_hooks


def test_clipping_is_of_adjustment_not_generated_age(model, target):
    reference = np.full(age.REFERENCE_COUNT, -4.0)
    noisy = torch.full((2, 1), 5.0)
    with age.guided_age_sampling(model, target, reference) as audit:
        adjusted, _ = model._denoise_fn(noisy, torch.ones((2, 1)), torch.ones(2), sigma=torch.ones_like(noisy))
    original = model._denoise_fn.calls[-1][2]
    torch.testing.assert_close(adjusted - original, torch.full_like(original, .2))
    assert torch.all(adjusted > 1.0)  # Values above age100 are not clipped away.
    assert audit["clipped_adjustment_count"] == audit["prediction_count"] == 2
    assert audit["max_abs_adjustment_encoded"] == .2
    assert audit["max_abs_raw_adjustment_encoded"] > .2


# Verbatim dedented historical UnifiedCtimeDiffusion.edm_update, lines402-509.
# Full original source SHA256: 9d733d19d66a11644b6b4fccf3d15085ed6983a86b89c11c1113821d6ce065cd
# The historical predeclared_plan.json pins this exact original source.
# Keep the fixture byte-for-byte; it exercises the native control flow without
# importing the full architecture or opening any checkpoint/private input.
NATIVE_EDM_UPDATE_SOURCE = '''def edm_update(
        self, x_num_cur, x_cat_cur, i,\x20
        t_cur, t_next, t_hat,
        sigma_num_cur, sigma_num_next, sigma_num_hat,\x20
        sigma_cat_cur, sigma_cat_next, sigma_cat_hat,
        correction_cb=None,
    ):
    """
    i = T-1,...,0
    """
    cfg = self.y_only_model is not None

    b = x_num_cur.shape[0]
    has_cat = len(self.num_classes) > 0

    # Get x_num_hat by move towards the noise by a small step
    x_num_hat = x_num_cur + (sigma_num_hat ** 2 - sigma_num_cur ** 2).sqrt() * S_noise * torch.randn_like(x_num_cur)
    # Get x_cat_hat
    move_chance = -torch.expm1(sigma_cat_cur - sigma_cat_hat)    # the incremental move change is 1 - alpha_t/alpha_s = 1 - exp(sigma_s - sigma_t)
    x_cat_hat, _ = self.q_xt(x_cat_cur, move_chance) if has_cat else (x_cat_cur, x_cat_cur)

    # Get predictions
    x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_hat.dtype) if has_cat else x_cat_hat
    denoised, raw_logits = self._denoise_fn(
        x_num_hat.float(), x_cat_hat_oh,
        t_hat.squeeze().repeat(b), sigma=sigma_num_hat.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
    )

    # Apply cfg updates, if is in cfg mode
    is_bin_class = len(self.num_mask_idx) == 0
    is_learnable = self.scheduler=="power_mean_per_column"
    if cfg:
        if not is_learnable:
            sigma_cond = sigma_num_hat
        else:
            if is_bin_class:
                sigma_cond = (0.002 ** (1/7) + t_hat * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
            else:
                sigma_cond = sigma_num_hat[self.num_mask_idx]
        y_num_hat = x_num_hat.float()[:, self.num_mask_idx]
        idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
        y_cat_hat = x_cat_hat_oh[:,idx]
        y_only_denoised, y_only_raw_logits = self.y_only_model(
            y_num_hat,\x20
            y_cat_hat,
            t_hat.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
        )

        denoised[:, self.num_mask_idx] *= 1 + self.w_num
        denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised

        mask_logit_idx = [self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]
        mask_logit_idx = np.concatenate(mask_logit_idx) if len(mask_logit_idx)>0 else np.array([])

        raw_logits[:, mask_logit_idx] *= 1 + self.w_cat
        raw_logits[:, mask_logit_idx] -= self.w_cat*y_only_raw_logits

    # Euler step
    d_cur = (x_num_hat - denoised) / sigma_num_hat
    x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * d_cur

    # Unmasking
    x_cat_next = x_cat_cur
    q_xs = torch.zeros_like(x_cat_cur).float()
    if has_cat:
        logits = self._subs_parameterization(raw_logits, x_cat_hat)
        alpha_t = torch.exp(-sigma_cat_hat).unsqueeze(0).repeat(b,1)
        alpha_s = torch.exp(-sigma_cat_next).unsqueeze(0).repeat(b,1)
        x_cat_next, q_xs = self._mdlm_update(logits, x_cat_hat, alpha_t, alpha_s)

    # Optional marginal correction (inference-time, no gradients)
    if correction_cb is not None:
        # step index counts down from T-1 to 0; provide total steps for scheduling
        x_num_next, x_cat_next = correction_cb(
            x_num_next, x_cat_next, step=i, total_steps=self.num_timesteps
        )

    # Apply 2nd order correction.
    if self.sampler_params['second_order_correction']:
        if i > 0:
            x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_next.dtype) if has_cat else x_cat_hat
            denoised, raw_logits = self._denoise_fn(
                x_num_next.float(), x_cat_hat_oh,
                t_next.squeeze().repeat(b), sigma=sigma_num_next.unsqueeze(0).repeat(b,1)
            )
            if cfg:
                if not is_learnable:
                    sigma_cond = sigma_num_next
                else:
                    if is_bin_class:
                        sigma_cond = (0.002 ** (1/7) + t_next * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                    else:
                        sigma_cond = sigma_num_next[self.num_mask_idx]
                y_num_next = x_num_next.float()[:, self.num_mask_idx]
                idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
                y_cat_hat = x_cat_hat_oh[:, idx]
                y_only_denoised, y_only_raw_logits = self.y_only_model(
                    y_num_next,
                    y_cat_hat,
                    t_next.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
                )
                denoised[:, self.num_mask_idx] *= 1 + self.w_num
                denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised

            d_prime = (x_num_next - denoised) / sigma_num_next
            x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * (0.5 * d_cur + 0.5 * d_prime)

    return x_num_next, x_cat_next, q_xs
'''


def native_public_model():
    assert hashlib.sha256(NATIVE_EDM_UPDATE_SOURCE.encode()).hexdigest() == \
        "21be5cf55f25effe89bcc1a5c7b5e3f1828ba295f8770d53b6658946649ce042"
    namespace = {"torch": torch, "np": np, "S_noise": 1.0}
    exec(compile(NATIVE_EDM_UPDATE_SOURCE, "historical_edm_update_public_fixture", "exec"), namespace)

    class NativePublicModel(PublicModel):
        edm_update = namespace["edm_update"]

        def __init__(self):
            super().__init__()
            self.num_mask_idx = []
            self.scheduler = "power_mean"
            self.sampler_params = {"second_order_correction": True}
            self.num_timesteps = 50

        def q_xt(self, categorical, move_chance):
            # Public categorical stub; numeric update is the actual native code.
            return categorical, torch.zeros_like(categorical, dtype=torch.float32)

        def to_one_hot(self, categorical):
            return torch.nn.functional.one_hot(categorical[:, 0], num_classes=3)

        def _mdlm_update(self, logits, categorical, alpha_t, alpha_s):
            return categorical, torch.zeros_like(categorical, dtype=torch.float32)

    return NativePublicModel().eval()


def actual_native_step(model, numeric, index, sigma, sigma_next):
    categorical = torch.full_like(numeric, 2, dtype=torch.long)
    t_cur = torch.tensor([index / 49.0], dtype=numeric.dtype)
    t_next = torch.tensor([(index - 1) / 49.0], dtype=numeric.dtype) if index > 0 else None
    current = torch.tensor([sigma], dtype=numeric.dtype)
    following = torch.tensor([sigma_next], dtype=numeric.dtype)
    cat_sigma = torch.tensor([.4], dtype=numeric.dtype)
    return model.edm_update(numeric, categorical, index, t_cur, t_next, t_cur,
                            current, following, current,
                            cat_sigma, cat_sigma, cat_sigma)


def test_actual_historical_edm_heun_uses_both_age_adjusted_predictions(target, reference):
    model = native_public_model()
    initial = torch.tensor([[-.6], [.4]], dtype=torch.float32)
    with age.guided_age_sampling(model, target, reference) as audit:
        result, _, _ = actual_native_step(model, initial, index=1, sigma=1.0, sigma_next=.4)
    assert audit["hook_calls"] == 2
    first, second = model._denoise_fn.calls
    x_hat, sigma_hat, raw_first, _ = first
    x_euler, sigma_next, raw_second, _ = second
    centers, weights = age.target_components(target)
    delta_first, _ = age.age_density_adjustment(x_hat, sigma_hat, centers, weights, reference)
    delta_second, _ = age.age_density_adjustment(x_euler, sigma_next, centers, weights, reference)
    d_first = (x_hat - (raw_first + delta_first.to(raw_first.dtype))) / sigma_hat
    d_second = (x_euler - (raw_second + delta_second.to(raw_second.dtype))) / sigma_next
    expected = x_hat + (sigma_next - sigma_hat) * (.5 * d_first + .5 * d_second)
    assert torch.equal(result, expected)
    discarded_second = x_hat + (sigma_next - sigma_hat) * (
        .5 * d_first + .5 * ((x_euler - raw_second) / sigma_next))
    assert not torch.equal(result, discarded_second)
    assert audit["hook_removed"]


def test_actual_historical_final_step_uses_one_denoiser_call(target, reference):
    model = native_public_model()
    with age.guided_age_sampling(model, target, reference) as audit:
        result, _, _ = actual_native_step(model, torch.tensor([[-.6], [.4]]),
                                          index=0, sigma=.002, sigma_next=0.0)
    assert audit["hook_calls"] == 1 and audit["prediction_count"] == 2
    assert torch.isfinite(result).all() and audit["hook_removed"]


def test_actual_historical_512_row_fifty_step_hook_count_is_792(target, reference):
    model = native_public_model()
    # A public sigma grid suffices for native branch/call-count integration;
    # this is not a replacement for the pinned real model and GPU replay gate.
    levels = torch.logspace(math.log10(.002), math.log10(80.), 50)
    with torch.random.fork_rng(), age.guided_age_sampling(model, target, reference) as audit:
        torch.manual_seed(7241)
        outputs = []
        for _ in range(8):
            numeric = torch.randn((64, 1)) * levels[-1]
            for index in reversed(range(50)):
                next_level = float(levels[index - 1]) if index > 0 else 0.0
                numeric, _, _ = actual_native_step(model, numeric, index,
                                                   float(levels[index]), next_level)
            outputs.append(numeric)
    assert len(model._denoise_fn.calls) == audit["hook_calls"] == 792
    assert audit["prediction_count"] == 50688
    assert torch.cat(outputs).shape == (512, 1)
    assert torch.isfinite(torch.cat(outputs)).all()
    assert audit["hook_removed"]
