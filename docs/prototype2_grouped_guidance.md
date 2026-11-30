# Compare detailed and grouped occupation/industry guidance

## Question and fixed design

Does guidance based on broader occupation and industry groups improve the
generated data compared with detailed guidance at the same strength?

The trained B model, its detailed category vocabulary, the retained private
hint file, calibration recipe, and three generation seeds stay fixed. This
experiment changes how the OCC and IND guidance offsets are calculated. All
four active conditions guide the other categorical columns in the same way at
the same strength.

| Condition | Strength | OCC/IND hint resolution | Other categorical hints |
| --- | ---: | --- | --- |
| `zero` | 0 | No guidance | No guidance |
| `cached_all_s050` | 0.5 | Original detailed categories | SEX, RACE, HISPAN, EDUCD at 0.5 |
| `cached_all_s100` | 1 | Original detailed categories | SEX, RACE, HISPAN, EDUCD at 1 |
| `cached_grouped_occ_ind_all_s050` | 0.5 | 8 OCC groups and 16 IND groups | SEX, RACE, HISPAN, EDUCD at 0.5 |
| `cached_grouped_occ_ind_all_s100` | 1 | 8 OCC groups and 16 IND groups | SEX, RACE, HISPAN, EDUCD at 1 |

There are **five conditions and 15 saved datasets**: three draws of 512 rows per
condition, with seeds 12026, 12126, and 12226. The two primary comparisons are
grouped versus detailed at 0.5 and grouped versus detailed at 1. Each comparison
has three matched draws. These draws share one trained B fit and do not measure
variation between independently trained models.

The mapping is `raise_occ8_ind16_v1`, already validated against the exact
ordered 531-code OCC and 266-code IND schema. Its pinned SHA-256 is
`89cc4a8c5aceee53f3d9705e39e2c9dacd0776c74471c1629a3ad1fbe74ae740`.
Unknown codes fail validation. Code 0, special code 9920, and military categories
retain their declared groups. Counts of detailed codes describe possible
categories, not counts of people.

## What a grouped hint means

The **target** is the retained private estimate of each column's category
proportions. The **B reference** is the separate calibration sample generated
from frozen B: 4,096 rows, seed 13026, batch 64. The **real holdout** is the fixed
512-row reference used to score fidelity after generation. These are three
different objects.

For group `g`, the grouped target and reference probabilities are sums:

```text
group_target[g] = sum(fine_target[j] for j in group g)
group_reference[g] = sum(fine_B_reference[j] for j in group g)
group_offset[g] = strength * clip(
    log(max(group_target[g], 1e-8)) - log(max(group_reference[g], 1e-8)),
    -2, 2)
```

Every detailed category in group `g` receives that group's offset. The model
still generates its original detailed categories. The probabilities are added
**before** taking the logarithm; averaging detailed offsets would be a different
experiment. The existing normalized probabilities already include the original
pseudocount treatment. No new smoothing or coarse private measurement is added.

The workflow reconstructs and checks all three historical B and C draws and
zero-guidance sample/RNG equivalence before running the new conditions. It
retains the passing zero and detailed-strength-1 replay samples as controls.
The three detailed-strength-0.5 draws and six grouped draws are then generated.

## What is reported

The archive contains the original fine-category diagnostics, separate AGE-only
permutation diagnostics, and a new grouped report. The new report scores OCC,
IND, OCC × IND, AGE × OCC, AGE × IND, and AGE × OCC × IND at both detailed and
grouped resolutions against the same real holdout. It includes all six direct
grouped-versus-detailed comparisons and all twelve guided-versus-zero
comparisons, as well as 20 dependent real-real controls.

For a histogram query, `L1 = sum(abs(synthetic_probability - holdout_probability))`.
Its range is 0–2 and lower values mean closer agreement with that reference.
A positive `candidate_minus_baseline` error means the candidate is worse.
Compare methods at the **same resolution**: grouping can reduce L1 by itself,
so a lower grouped-resolution error than a detailed-resolution error does not
establish a better generator. Cached-target distances are reported separately
from real-holdout fidelity.

There is no AGE hint in this experiment. AGE is measured in the diagnostics;
AGE-only permutation is an analysis, not AGE guidance. Adding an AGE hint is a
separate planned intervention. This experiment also performs no retraining and
no new private hint release. It tests guidance using sums of the existing fine
hints, not the accuracy of a newly measured coarse private target. The exact
reference diagnostics remain nonprivate local research; no end-to-end private
release is claimed.

## 1. Prepare a separate Rivanna checkout

Run this in a Rivanna login terminal. The read-only file check below is suitable
for the login node; generation runs only after Slurm allocates the GPU. The
setup resolves the published branch once and pins a detached worktree to that
commit. For an exact reviewed handoff, use the full commit supplied in chat.

```bash
(
  set -euo pipefail
  cd "$HOME/projects/raise-pgm-followup/RaiseLab"
  git fetch origin codex/prototype2-grouped-guidance
  RAISE_GROUPED_COMMIT=$(git rev-parse FETCH_HEAD)
  mkdir -p "$HOME/projects/raise-guidance-grouped"
  git worktree add --detach \
    "$HOME/projects/raise-guidance-grouped/RaiseLab" \
    "$RAISE_GROUPED_COMMIT"
)
```

If the destination already exists, inspect its recorded commit and status. Do
not delete it or change a checkout used by a queued/running job.

## 2. Verify the files and submit once

The grouping path uses the package already installed and schema-validated on
Rivanna. The original GPU Python is invoked directly; no module or environment
activation step is needed.

```bash
(
  set -euo pipefail
  umask 077
  cd "$HOME/projects/raise-guidance-grouped/RaiseLab"
  [[ -z "$(git status --porcelain --untracked-files=normal)" ]]

  RAISE_ORIGINAL_PROJECT="$HOME/projects/TabDiff-prototype2"
  RAISE_ORIGINAL_RUN="/scratch/asj7gw/tabdiff-p2/runs/gpu_longrun_v1p1_22692665"
  RAISE_PILOT_DIR="$RAISE_ORIGINAL_PROJECT/pipeline_runs/prototype2_cpu/ipums_2048"
  RAISE_GROUPING="$HOME/projects/raise-grouping-prep-v1/RAISE_OCC_IND_grouping_v1/grouping.json"
  RAISE_GUIDANCE_PYTHON="$HOME/.conda/envs/tabdiff-p2-gpu/bin/python"
  export RAISE_GUIDANCE_PYTHON

  "$RAISE_GUIDANCE_PYTHON" -B scripts/run_prototype2_grouped_guidance.py \
    --check-files \
    --project-root "$RAISE_ORIGINAL_PROJECT" --run-dir "$RAISE_ORIGINAL_RUN" \
    --data-npz "$RAISE_PILOT_DIR/pilot_data.npz" --schema "$RAISE_PILOT_DIR/schema.json" \
    --grouping "$RAISE_GROUPING"

  mkdir -p pipeline_runs/slurm
  RAISE_RECEIPT="$PWD/pipeline_runs/grouped_guidance_submission"
  mkdir -m 700 "$RAISE_RECEIPT"
  printf 'One submission attempt. Preserve this receipt if the terminal disconnects.\n' \
    > "$RAISE_RECEIPT/attempt.txt"
  git rev-parse HEAD > "$RAISE_RECEIPT/source_commit.txt"
  sbatch --parsable --account=raiselab \
    slurm/prototype2_grouped_guidance.sbatch \
    "$RAISE_ORIGINAL_PROJECT" "$RAISE_ORIGINAL_RUN" \
    "$RAISE_PILOT_DIR/pilot_data.npz" "$RAISE_PILOT_DIR/schema.json" \
    "$RAISE_GROUPING" > "$RAISE_RECEIPT/sbatch_response.txt"
  RAISE_JOB_RESPONSE=$(cat "$RAISE_RECEIPT/sbatch_response.txt")
  RAISE_GROUPED_JOB="${RAISE_JOB_RESPONSE%%;*}"
  [[ "$RAISE_GROUPED_JOB" =~ ^[0-9]+$ ]]
  printf '%s\n' "$RAISE_GROUPED_JOB" > "$RAISE_RECEIPT/job_id.txt"
  printf 'Submitted job %s\nReceipt: %s\n' "$RAISE_GROUPED_JOB" "$RAISE_RECEIPT"
)
```

The file check should begin `FILES VERIFIED:` and mention the pinned
531-to-8 OCC and 266-to-16 IND map. The receipt directory is created exclusively;
an existing receipt stops the block before a duplicate submission. Preserve and
inspect it. Do not rerun the submission block to check progress.

The job requests one A6000 GPU, one CPU, 8 GB memory, and a six-hour maximum.
That maximum is a resource limit, not a runtime estimate. The launcher completes
all diagnostics on the same allocation and preserves partial output on failure.

## 3. Check progress, including after reconnecting

Opening a new Rivanna login terminal does not cancel a submitted Slurm job.
Restore the saved job number and inspect the queue, accounting, and log:

```bash
cd "$HOME/projects/raise-guidance-grouped/RaiseLab"
RAISE_RECEIPT="$PWD/pipeline_runs/grouped_guidance_submission"
RAISE_GROUPED_JOB=$(cat "$RAISE_RECEIPT/job_id.txt")
squeue -j "$RAISE_GROUPED_JOB" -o "%.18i %.12T %.10M %R"
sacct -j "$RAISE_GROUPED_JOB" --format=JobID,State%20,ExitCode,Elapsed,Start,End
RAISE_GROUPED_LOG="pipeline_runs/slurm/prototype2-grouped-${RAISE_GROUPED_JOB}.out"
if [[ -f "$RAISE_GROUPED_LOG" ]]; then
  tail -n 100 "$RAISE_GROUPED_LOG"
else
  printf 'No log file yet; check the queue state above.\n'
fi
```

If `job_id.txt` is missing because the connection ended during submission, read
`sbatch_response.txt`. A parsable response can be `jobnumber` or
`jobnumber;cluster`; the job number is the part before the semicolon. If the
response is empty or ambiguous, inspect
`squeue --user="$USER" --name=prototype2-grouped` and accounting before another
submission. A job leaving the queue may have completed; `sacct` distinguishes
completion from failure.

## 4. Confirm completion and download the report archive

After accounting shows `COMPLETED` and exit `0:0`, run:

```bash
RAISE_GROUPED_OUT="$PWD/pipeline_runs/grouped_guidance_${RAISE_GROUPED_JOB}"
cat "$RAISE_GROUPED_OUT/COMPLETED.txt"
cat "$RAISE_GROUPED_OUT/completion_summary.json"
cat "$RAISE_GROUPED_OUT/generation/summary.txt"
ls -lh "$RAISE_GROUPED_OUT/aggregate_reports.tar.gz"
```

Expected: mode `grouped`, 5 conditions, 15 samples, all checks true, and zero new
training fits or private marginal releases. The final completion gate verifies
generation/source/sample hashes, the exact condition plan and grouping,
historical replay gates, both sets of paired comparisons, and all three
analyses. A failed gate prevents the final completion marker and report archive.

In the Rivanna Files browser, open
`projects/raise-guidance-grouped/RaiseLab/pipeline_runs/grouped_guidance_JOBNUMBER`,
select **aggregate_reports.tar.gz**, and click **Download**. Download the archive
file itself. It contains 26 explicitly selected report files, including the
public mapping and its audit. Raw samples, checkpoints, cached target vectors,
and calibration probability vectors remain outside that archive.

Upload the downloaded archive for analysis. Keep the job output and receipt in
place so the results can be traced to the exact source commit and saved inputs.
