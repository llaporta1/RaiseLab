# One follow-up: group industry, keep occupation detailed

## Question and fixed setup

Does grouping **IND only** preserve the broad-industry improvement seen in the
OCC+IND study without the cost of grouping OCC?

The five conditions are:

| Condition | Categorical strength | OCC guidance | IND guidance |
|---|---:|---|---|
| `zero` | 0 | None | None |
| `cached_all_s050` | 0.5 | Detailed | Detailed |
| `cached_all_s100` | 1 | Detailed | Detailed |
| `cached_grouped_ind_all_s050` | 0.5 | Detailed | 16 public groups |
| `cached_grouped_ind_all_s100` | 1 | Detailed | 16 public groups |

All active conditions guide all six categorical columns. The only change within
each strength is how IND offsets are calculated. The code verifies that the
SEX, RACE, HISPAN, EDUCD, and OCC offset vectors are exactly identical to the
detailed control. Generated categorical values can still change through the
joint sampling process.

Keep the existing B checkpoint, cached private target, fine output vocabulary,
sampler, three generation seeds (12026, 12126, 12226), and 512 rows per draw.
The B reference remains 4096 rows, seed 13026, batch size 64. Historical B/C and
zero-guidance replay gates run for all three draws before any new conditions.
There are 15 retained datasets, one trained B, no new training, no new private
hint, and no AGE guidance.

For an IND group G, the offset is

    strength * clip(log(sum(target[k] for k in G) /
                        sum(B_reference[k] for k in G)), -2, 2).

The same group offset is assigned to each original IND category in that group.
The target is the already saved private probability vector. This study does not
estimate a new private histogram over broad categories.

## Submit on Rivanna

Use a new physical checkout at `$HOME/projects/raise-guidance-ind-only/RaiseLab`.
Check out the exact reviewed commit supplied with the handoff. The previous
experiment folders remain valid records.

From that checkout, define:

```bash
RAISE_ORIGINAL_PROJECT="$HOME/projects/TabDiff-prototype2"
RAISE_ORIGINAL_RUN="/scratch/asj7gw/tabdiff-p2/runs/gpu_longrun_v1p1_22692665"
RAISE_PILOT_DIR="$RAISE_ORIGINAL_PROJECT/pipeline_runs/prototype2_cpu/ipums_2048"
RAISE_GROUPING="$HOME/projects/raise-grouping-prep-v1/RAISE_OCC_IND_grouping_v1/grouping.json"
RAISE_GUIDANCE_PYTHON="$HOME/.conda/envs/tabdiff-p2-gpu/bin/python"
```

First run the read-only file check. It imports no numerical libraries, loads no
checkpoint, and performs no sampling:

```bash
"$RAISE_GUIDANCE_PYTHON" -B scripts/run_prototype2_grouped_guidance.py \
  --check-files --grouping-scope ind_only \
  --project-root "$RAISE_ORIGINAL_PROJECT" --run-dir "$RAISE_ORIGINAL_RUN" \
  --data-npz "$RAISE_PILOT_DIR/pilot_data.npz" \
  --schema "$RAISE_PILOT_DIR/schema.json" --grouping "$RAISE_GROUPING"
```

Then submit exactly once. The receipt directory is exclusive so a repeated
paste stops instead of submitting another job:

```bash
mkdir -p pipeline_runs/slurm
RAISE_RECEIPT="$PWD/pipeline_runs/ind_only_submission"
mkdir "$RAISE_RECEIPT"
RAISE_SUBMISSION=$(sbatch --parsable --account=raiselab \
  slurm/prototype2_ind_only_guidance.sbatch \
  "$RAISE_ORIGINAL_PROJECT" "$RAISE_ORIGINAL_RUN" \
  "$RAISE_PILOT_DIR/pilot_data.npz" "$RAISE_PILOT_DIR/schema.json" \
  "$RAISE_GROUPING")
RAISE_JOB="${RAISE_SUBMISSION%%;*}"
[[ "$RAISE_JOB" =~ ^[0-9]+$ ]]
printf '%s\n' "$RAISE_JOB" > "$RAISE_RECEIPT/job_id.txt"
git rev-parse HEAD > "$RAISE_RECEIPT/commit.txt"
printf 'Submitted IND-only job %s\nReceipt: %s\n' "$RAISE_JOB" "$RAISE_RECEIPT"
```

Run setup and submission in a subshell with `set -euo pipefail` and `umask 077`.
If submission fails or a receipt is incomplete, inspect `squeue -u "$USER"`
before any retry; do not delete the receipt and blindly resubmit.

## Reconnect and inspect

```bash
cd "$HOME/projects/raise-guidance-ind-only/RaiseLab"
RAISE_JOB=$(cat pipeline_runs/ind_only_submission/job_id.txt)
squeue -j "$RAISE_JOB" -o '%.18i %.12T %.10M %R'
sacct -j "$RAISE_JOB" --format=JobID,State%20,ExitCode,Elapsed,Start,End
RAISE_LOG="pipeline_runs/slurm/prototype2-ind-only-${RAISE_JOB}.out"
if [[ -f "$RAISE_LOG" ]]; then tail -n 60 "$RAISE_LOG"; fi
```

A terminal disconnect does not cancel a submitted batch job. Pending priority
means it has not started; no sampling log may exist yet.

On successful completion:

```bash
RAISE_OUT="$PWD/pipeline_runs/ind_only_guidance_${RAISE_JOB}"
cat "$RAISE_OUT/COMPLETED.txt"
cat "$RAISE_OUT/completion_summary.json"
cat "$RAISE_OUT/generation/summary.txt"
ls -lh "$RAISE_OUT/aggregate_reports.tar.gz"
```

Download that **file** from its output folder in the Rivanna Files interface.
The 26-file archive contains aggregate reports and provenance, excluding sample
arrays, checkpoint files, and target/reference probability vectors.

## Read the result

Use the six matched grouped-minus-detailed contrasts: three draws at each
strength. Review broad IND L1 first, then detailed IND L1, broad/detailed
OCC–IND relationships, other one-/two-column scores, and AGE tail diagnostics.
All L1 comparisons use the same resolution on both sides; broad and detailed
L1 are different questions. L1 is the sum of absolute probability differences,
with range 0–2 and lower values meaning closer distributions.

Keep all three draws and both strengths in the report. These are generation
draws from one fit and one cached private target, not independent training
replicates or repeated private releases. No end-to-end DP release is claimed.
The subsequent AGE pilot uses historical detailed categorical C at strength 1,
independent of this test's outcome.
