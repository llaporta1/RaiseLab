# Frozen-B AGE guidance pilot: method and limits

## Question and fixed comparison

Does an additional, separately measured AGE hint improve the saved B model's
age distribution and its relationships with other columns?

The four planned arms are B, historical C, B+AGE, and C+AGE. Historical C retains
the original six detailed categorical hints and categorical guidance strength
1. The AGE-on arms use AGE strength 1. These comparisons use the same trained B
checkpoint, historical categorical target, generation seeds, sample sizes,
reference recipe, and native diffusion schedule. The IND-only grouping study
comes first; its winner is not substituted into the AGE experiment.

This is a sampling intervention. It does not retrain B, change AGE's encoding,
replace continuous AGE with an ordinal column, or clamp final generated ages.
The declared valid AGE range remains 0–100, and violations remain measurable.
The source cohort is ages 18–65, which is a separate diagnostic range.

## One additional private hint

The selected pilot allocation is epsilon_AGE = 1/6 with delta_AGE = 0 under the
same add/remove-one-record convention used for the existing categorical
histograms. This allocation is a new prespecified choice for this experiment;
it was not an already completed release in the preceding experiments.

The target is one histogram over these nine fixed bands:

| Band | Integer ages represented |
|---|---|
| [0,18) | 0–17 |
| [18,25) | 18–24 |
| [25,35) | 25–34 |
| [35,45) | 35–44 |
| [45,55) | 45–54 |
| [55,66) | 55–65 |
| [66,75) | 66–74 |
| [75,85) | 75–84 |
| [85,101) | 85–100 |

The whole vector has L1 sensitivity 1: adding or removing a person changes one
bin count by one. Independent Laplace noise therefore has scale 1/epsilon_AGE
= 6 **per count**, not 9/epsilon_AGE. The existing categorical mechanism also
used scale 6 for each of its six histograms after allocating epsilon 1 across
them. Negative noisy counts are floored at zero, the established positive
pseudocount is added, and the vector is normalized. This normalization is
post-processing. The target creator owns the exact release implementation and
metadata; the guidance core never reads TRAIN or creates a target.

Create one target with fresh, undisclosed entropy and cache it once. Every
AGE-on arm and draw reuses exactly this target. Do not seed its privacy noise
with a published generation seed or redraw a disappointing target. An existing
target must be validated and reused, not overwritten. No true histogram, true
AGE mean, or privacy-noise seed belongs in the target release.

The individual mechanism accounting adds epsilon 1/6 to B+AGE and to C+AGE.
For reference, historical C already includes the epsilon-1 categorical target
as well as B's training cost. These arms do not use equal privacy budgets.
Repeated generation from the same protected model and cached targets is
post-processing of those mechanisms. Exact holdout diagnostics and the local
research workflow still do not constitute an end-to-end DP release claim.
The research floating-point implementation is not production privacy
certification. Dwork and Roth's Example 3.2 and Proposition 2.1 support the
histogram sensitivity and post-processing statements, respectively [1].

## Build smooth densities without modifying saved AGE values

The numeric representation is unchanged:

\[
x=(\mathrm{AGE}_{years}-50)/50.
\]

Let q_j be the cached private probability of target band j. Distribute q_j
uniformly over its fixed integer ages, then place a Gaussian component at each
encoded integer age a. Thus the 101 target mixture weights are

\[
w_a=q_{j(a)}/|A_{j(a)}|,\qquad a\in\{0,\ldots,100\}.
\]

This public expansion adds no private query. It avoids placing an entire broad
band's probability at a single midpoint. It nevertheless imposes a uniform
within-band assumption; the histogram contains no information about the finer
age pattern within a band.

The new target boundary is **66**, so observed age65 shares the 55–65 band.
Using the old evaluation boundary65 for this uniform expansion would spread
age65's band mass across ages66–74. The existing evaluation edges
`[0,18,25,35,45,55,65,75,85,101]`, including its outside-tail cells, remain
unchanged. Target-fit and holdout-fit therefore refer to explicitly different
workloads and must be labeled accordingly.

The reference density uses all 4096 continuous encoded AGE values from the
historical frozen-B reference recipe: seed 13026, batch 64. Every value, including
values below 0 and above 100 years, remains in the reference. No reference age is
rounded, projected into a band, or clipped. Each reference value has equal
mixture weight 1/4096. The reference is generated from B, not estimated by
reading another real-data statistic.

Both densities use fixed Gaussian bandwidth h=5years/50=0.1 in encoded units.
At native numerical noise level sigma, the common Gaussian variance is

\[
v_\sigma=h^2+\sigma^2.
\]

Call the resulting target and reference densities Q_sigma and R_sigma. Positive
band weights and h>0 make these smooth, positive densities. Gaussian tails are
intentional: this is not a hard support constraint.

## Correction during diffusion

The denoiser/score relation in EDM is

\[
s(x,\sigma)=(D(x,\sigma)-x)/\sigma^2.
\]

This is equation3 of Karras et al. [2]. A proposed marginal density-ratio field
adds

\[
g(x,\sigma)=\partial_x\log Q_\sigma(x)
             -\partial_x\log R_\sigma(x)
\]

to the model's AGE score, evaluated at the **current noisy AGE passed into the
denoiser**. It is not a gradient evaluated at the denoised prediction, and it
does not require differentiating through the model.

For a Gaussian mixture with component centers c_k and posterior component
weights alpha_k(x,sigma), define

\[
m(x,\sigma)=\sum_k\alpha_k(x,\sigma)c_k.
\]

Its score is `(m-x)/v_sigma`. The implementation computes the raw denoiser
adjustment using the algebraically equivalent, more stable expression

\[
\Delta D_{raw}
=\gamma\frac{\sigma^2}{\sigma^2+h^2}
  \left[m_Q(x,\sigma)-m_R(x,\sigma)\right].
\]

Posterior weights use float64 softmax of Gaussian log masses; the code does not
divide by tiny density estimates. Gamma is1 in the pilot. The fixed adjustment
cap is10years/50=0.2 encoded:

\[
\Delta D=\operatorname{clip}(\Delta D_{raw},-0.2,0.2),\qquad
D_{AGE}=D+\Delta D.
\]

Only the adjustment is capped. Denoised predictions and final AGE values are
not clamped to0–100 or18–65. The adjustment is cast back to the original
denoiser dtype before addition. The raw maximum, capped maximum, and number of
capped predictions are reported. The positive bandwidth makes the adjustment
tend to zero as sigma tends to zero. The stand-alone mathematical helper
defines sigma0 by this limit; the actual denoiser hook rejects nonpositive
sigma because the native sampler divides by sigma at denoiser evaluations.

This is a **new research heuristic**, not a method validated by the cited
papers and not a guarantee of matching the target marginal. Even without the
cap, multiplying a joint density by a ratio of separately smoothed marginals
at each noise scale need not produce a diffusion-consistent joint process.
Finite reference estimation, B's learned score error, within-band assumptions,
smoothing, and the cap introduce additional approximation. Classifier guidance
provides related precedent for changing sampling through an auxiliary score,
but it does not establish validity or utility of this particular ratio field
[3]. TabDiff's mixed numeric/categorical sampler motivates preserving the
native joint trajectory rather than replacing completed rows [4].

## Hook placement and exact zero

The historical `UnifiedCtimeDiffusion.edm_update` invokes `_denoise_fn` once
before its Euler update and again for Heun correction except at the final
step. `guided_age_sampling` installs a temporary torch forward hook with
`with_kwargs=True` on this denoiser, obtains the actual `sigma` keyword, and
returns `(adjusted_numeric_prediction, original_raw_logits)`.

The historical `correction_cb` is unsuitable for this method: it runs between
Euler and Heun, and the later Heun formula can overwrite a numeric correction
made there. A denoiser hook reaches both required stages without changing
historical source files. With50 native steps and8 batches of64, the expected
active count is8*(50+49)=792 denoiser calls and50,688 corrected predictions per
512-row draw. The runner must check this against the pinned sampler settings.

Categorical raw logits are returned as the same object. The existing
categorical hook operates later at `_subs_parameterization`, so the two hooks
compose. Later categorical draws may still change because AGE changes the
inputs of the joint model; unchanged final categorical columns are not an
appropriate invariant for active AGE guidance.

At AGE strength 0, the context performs no numerical imports, density
validation, model access, hook registration, tensor addition, or random draw.
Targets and reference values may therefore be absent for this gate. The active
hook is removed in a `finally` block, and preexisting forward-hook maps must be
restored exactly. Nested active AGE contexts are rejected.

## Required gates before measuring the AGE target

1. Public numerical fixtures: compare the analytic ratio field with an
   independent finite-difference derivative; check identical densities,
   opposite shifts, extreme finite noisy values, the sigma0 limit, and the
   adjustment bound. Verify that reference tails affect the field.
2. Public torch fixtures: exercise both Euler and Heun calls, sigma and dtype
   handling, original-logit identity, immutable inputs and model weights,
   categorical-hook composition, exception cleanup, and bitwise strength 0
   sample/RNG equality. These tests require torch and must not silently skip.
3. Pinned real GPU replay: before any new private measurement, reproduce all
   three saved historical B and C arrays. Separately compare each fresh plain
   B/C replay with its AGE-zero replay for exact arrays and consumed RNG state.
   The historical artifact does not contain a saved consumed RNG state; the
   RNG comparison is between the two new matched replay calls. These gates
   also retain the original checkpoint/input/source hash checks.
4. Active public-target smoke: use a fixed public target and the real model to
   exercise numeric guidance and its composition with categorical guidance;
   verify finite output, hook counts, cap accounting, and cleanup. Keep these
   synthetic smoke samples outside the scientific comparisons. Freeze the
   method before measuring a new private AGE target.
5. Only after the gates pass, create or validate the one cached AGE target and
   run the four planned arms with three matched generation draws each. Retain
   all planned conditions and failures; do not retry with a different target.

The public tests include a verbatim, dedented copy of the original
`edm_update` method. Its full source file hash is
`9d733d19d66a11644b6b4fccf3d15085ed6983a86b89c11c1113821d6ce065cd`, which
matches the retained historical plan. The dedented method fixture hash is
`21be5cf55f25effe89bcc1a5c7b5e3f1828ba295f8770d53b6658946649ce042`.
Tests execute that native method with a public denoiser and categorical stub,
show that both adjusted predictions enter the final Heun result, and observe
792 calls for 512 rows in eight batches and 50 steps. This checks the native
control flow without loading the trained architecture or private inputs; it
does not replace the real GPU gate.

## What to report

Separate target agreement from holdout fidelity. The saved `age_target_l1`
uses the new target bands with boundary 66 and two explicit tail cells:
ages below 0 and ages at least 101. If p denotes the synthetic probabilities
over these eleven cells and q is the cached nine-band target, its definition is

\[
\mathrm{AGE\ target\ L1}=\sum_{c=1}^{11}
  |p_c-[0,q_1,\ldots,q_9,0]_c|.
\]

Lower is better, with range 0–2. All generated rows count in the denominator;
there is no age rounding, clipping, filtering, or renormalizing after removal
of tails. Because the last target band is [85,101), generated ages strictly
above 100 and below 101 remain in that band. They are still invalid under the
declared 0–100 AGE range and are separately counted by the unchanged validity
diagnostic. `age_target_l1` must not be labeled as the existing holdout AGE L1,
which uses boundary 65 and a real holdout reference. The guidance helper
`target_band_l1` computes target agreement only from generated ages and the
cached target; it makes no new private measurement.

Report existing AGE one-way L1 against holdout, fractions outside 0–100 and
18–65, the six AGE pair errors, AGE-permutation
contrasts, and categorical relationship metrics as a guard against degradation.
Report matched B versus B+AGE and C versus C+AGE differences. Three generation
draws from one fitted B measure sampling variability, not between-fit
uncertainty. A better AGE histogram alone does not show that AGE relationships
have improved.

## Primary references

1. Cynthia Dwork and Aaron Roth. *The Algorithmic Foundations of Differential
   Privacy* (2014). Example3.2 (histogram sensitivity and Laplace noise),
   Proposition2.1 (post-processing), and composition discussion.
   https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf
2. Tero Karras et al. *Elucidating the Design Space of Diffusion-Based Generative
   Models*, NeurIPS2022. Equations1–3 and the Heun sampler.
   https://papers.neurips.cc/paper_files/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf
3. Prafulla Dhariwal and Alex Nichol. *Diffusion Models Beat GANs on Image
   Synthesis* (2021). Auxiliary classifier-gradient guidance.
   https://arxiv.org/abs/2105.05233
4. Juntong Shi et al. *TabDiff: a Mixed-type Diffusion Model for Tabular Data
   Generation*, ICLR2025. Mixed-type diffusion and sampling.
   https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c882988ce5fac487974ee4f415b96a9-Abstract-Conference.html
