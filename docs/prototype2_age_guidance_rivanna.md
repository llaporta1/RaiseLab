# Run the separate AGE hint pilot on Rivanna

## What this job answers

Does adding a private AGE hint improve AGE fidelity and relationships when we
keep the same trained B and the original categorical hints?

| Arm | Categorical guidance | AGE guidance |
|---|---|---|
| `zero` | Off | Off |
| `cached_all_s100` | Historical detailed C, strength 1 | Off |
| `age_only_s100` | Off | On, strength 1 |
| `cached_all_s100_age_s100` | Historical detailed C, strength 1 | On, strength 1 |

There are three matched 512-row draws per arm: 12 retained datasets. Compare
B+AGE with B and C+AGE with C, giving six matched AGE-effect comparisons. Keep
this report separate from the IND-only grouping experiment. Its categorical
baseline is historical C regardless of which grouping condition looks best.

This pilot makes one additional AGE histogram with epsilon 1/6, using the
add/remove adjacency convention and Laplace count-noise scale 6. It saves and
reuses that one noisy target. The new hint has nine public bands, with boundary
66 so integer age 65 is included in the 55–65 band. AGE remains continuous in B.
The numerical guidance uses a fixed 5-year smoothing bandwidth and a 10-year
cap on each denoiser adjustment. It does not clip the generated ages or train a
new model. See [the method note](prototype2_age_guidance_method.md) for equations,
assumptions, public sources, and limitations.

This is an additional-budget research pilot; it is not a comparison at equal
total privacy budgets or a certified end-to-end private release. Exact holdout
reports are descriptive local research. One B fit and one AGE target do not
measure variability across private fits or private target releases.

## Fixed order before the private AGE query

1. Verify the exact original data, schema, checkpoint, cached categorical
   target, source files, and sampler configuration.
2. Reproduce all three historical B/C samples and the categorical strength-zero
   array/RNG checks. Reconstruct the original 4096-row B reference.
3. Run six additional B/C samples with AGE strength zero. Require exact sample
   arrays and consumed RNG states against the fresh plain replays.
4. Exercise active AGE guidance with a fixed **public** AGE target and the
   original active C offsets. Require finite samples, unchanged B, cleanup, and
   exactly 792 numeric denoiser hooks / 50,688 predictions per 512-row draw.
   These smoke samples are excluded from the experiment.
5. Create the AGE hint once, or validate and reuse its complete cache. No retry
   can replace a partial cache or redraw a noisy target.
6. Generate the six new AGE-on samples, retaining the six successful B/C replay
   samples as controls. Run common diagnostics, 20 AGE-only permutations per
   sample, 20 dependent real-real controls, and the six direct AGE comparisons.

The production GPU checks run inside the batch job. Passing local software
fixtures does not establish that these GPU gates have passed.

## Separate checkout and cache

Use a new physical checkout at:

```text
$HOME/projects/raise-age-guidance-v1/RaiseLab
```

Use the exact commit supplied with the handoff. The persistent AGE target cache
is outside both that checkout's per-job output and the original project:

```text
$HOME/projects/raise-age-guidance-v1/age_target
```

**Do not create the `age_target` directory manually.** The target creator claims
it atomically when it is ready to make the one query. Do not delete or modify it
after a failed job. A complete cache is reusable; a partial cache requires
inspection and cannot be automatically redrawn.

## File check on the login node

From the new checkout, in a subshell using `set -euo pipefail` and `umask 077`:

```bash
RAISE_ORIGINAL_PROJECT="$HOME/projects/TabDiff-prototype2"
RAISE_ORIGINAL_RUN="/scratch/asj7gw/tabdiff-p2/runs/gpu_longrun_v1p1_22692665"
RAISE_PILOT_DIR="$RAISE_ORIGINAL_PROJECT/pipeline_runs/prototype2_cpu/ipums_2048"
RAISE_AGE_CACHE="$HOME/projects/raise-age-guidance-v1/age_target"
RAISE_GUIDANCE_PYTHON="$HOME/.conda/envs/tabdiff-p2-gpu/bin/python"

"$RAISE_GUIDANCE_PYTHON" -B scripts/run_prototype2_age_guidance.py \
  --check-files \
  --project-root "$RAISE_ORIGINAL_PROJECT" --run-dir "$RAISE_ORIGINAL_RUN" \
  --data-npz "$RAISE_PILOT_DIR/pilot_data.npz" \
  --schema "$RAISE_PILOT_DIR/schema.json" --age-target-cache "$RAISE_AGE_CACHE"
```

First-time success reports the AGE target cache as `absent`. This command
imports no numerical libraries, loads no checkpoint, samples no data, and
creates no target.

## Submit after IND-only

You may queue the AGE job with an `afterok` dependency on the new IND-only job.
It will become eligible only after the complete IND-only batch job exits
successfully, including diagnostics and completion checks. The AGE settings do
not depend on inspecting IND-only results, so this preserves the planned order
without a second live terminal session.

```bash
RAISE_IND_JOB=$(cat "$HOME/projects/raise-guidance-ind-only/RaiseLab/pipeline_runs/ind_only_submission/job_id.txt")
[[ "$RAISE_IND_JOB" =~ ^[0-9]+$ ]]
mkdir -p pipeline_runs/slurm
RAISE_RECEIPT="$PWD/pipeline_runs/age_guidance_submission"
mkdir "$RAISE_RECEIPT"
RAISE_SUBMISSION=$(sbatch --parsable --account=raiselab \
  --dependency="afterok:$RAISE_IND_JOB" \
  slurm/prototype2_age_guidance.sbatch \
  "$RAISE_ORIGINAL_PROJECT" "$RAISE_ORIGINAL_RUN" \
  "$RAISE_PILOT_DIR/pilot_data.npz" "$RAISE_PILOT_DIR/schema.json" \
  "$RAISE_AGE_CACHE")
RAISE_AGE_JOB="${RAISE_SUBMISSION%%;*}"
[[ "$RAISE_AGE_JOB" =~ ^[0-9]+$ ]]
printf '%s\n' "$RAISE_AGE_JOB" > "$RAISE_RECEIPT/job_id.txt"
printf '%s\n' "$RAISE_IND_JOB" > "$RAISE_RECEIPT/afterok_job_id.txt"
git rev-parse HEAD > "$RAISE_RECEIPT/commit.txt"
printf 'Submitted AGE job %s after IND-only job %s\nReceipt: %s\n' \
  "$RAISE_AGE_JOB" "$RAISE_IND_JOB" "$RAISE_RECEIPT"
```

The exclusive receipt directory makes a repeat paste stop before another
submission. If submission returns an error or the receipt has no job ID, inspect
`squeue -u "$USER"` before trying again; an interrupted command can have submitted
a job even if the terminal did not receive its response.

If IND-only completed long ago and Slurm rejects an expired dependency, verify
its `COMPLETED.txt` and `completion_summary.json` first. Then inspect the queue
and receipt before deciding whether to submit without a dependency. Do not
resubmit either scientific experiment merely to obtain a recent job ID.

## Reconnect and monitor both jobs

These commands reconstruct the variables after a terminal disconnect:

```bash
RAISE_IND_JOB=$(cat "$HOME/projects/raise-guidance-ind-only/RaiseLab/pipeline_runs/ind_only_submission/job_id.txt")
RAISE_AGE_JOB=$(cat "$HOME/projects/raise-age-guidance-v1/RaiseLab/pipeline_runs/age_guidance_submission/job_id.txt")
squeue -j "$RAISE_IND_JOB,$RAISE_AGE_JOB" -o '%.18i %.24j %.12T %.10M %R'
sacct -j "$RAISE_IND_JOB,$RAISE_AGE_JOB" --format=JobID,JobName%26,State%20,ExitCode,Elapsed
```

AGE showing `Dependency` while IND-only runs is expected. `Priority` means the
job is waiting for scheduling. If IND-only fails, AGE will not run under its
`afterok` dependency; inspect the IND-only failure first. A disconnected shell
does not cancel submitted batch jobs.

For the AGE log:

```bash
RAISE_AGE_REPO="$HOME/projects/raise-age-guidance-v1/RaiseLab"
RAISE_AGE_JOB=$(cat "$RAISE_AGE_REPO/pipeline_runs/age_guidance_submission/job_id.txt")
RAISE_LOG="$RAISE_AGE_REPO/pipeline_runs/slurm/prototype2-age-hint-${RAISE_AGE_JOB}.out"
if [[ -f "$RAISE_LOG" ]]; then tail -n 60 "$RAISE_LOG"; fi
```

## Collect the separate report

```bash
RAISE_AGE_OUT="$RAISE_AGE_REPO/pipeline_runs/age_guidance_${RAISE_AGE_JOB}"
cat "$RAISE_AGE_OUT/COMPLETED.txt"
cat "$RAISE_AGE_OUT/completion_summary.json"
cat "$RAISE_AGE_OUT/generation/summary.txt"
ls -lh "$RAISE_AGE_OUT/aggregate_reports.tar.gz"
```

Download `aggregate_reports.tar.gz` **inside** that job folder in the Rivanna
Files interface. This 27-file archive contains aggregate reports and provenance
only: no checkpoint, sample arrays, private target vector, or reference vector.

The AGE comparison report contains per-draw scores, six matched AGE effects,
and means/minimums/maximums across three draws. It retains all 85 common metrics,
33 AGE permutation fields, and the separate AGE-target L1: 119 metrics in all.
Focus on AGE one-way distribution error, rates
outside 0–100 and 18–65, AGE relationships with the six categorical features,
and changes in categorical relationships. A smaller AGE marginal error alone
does not establish an overall improvement.
