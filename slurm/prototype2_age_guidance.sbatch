#!/bin/bash
#SBATCH --job-name=prototype2-age-hint
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --output=pipeline_runs/slurm/%x-%j.out

# Submit from the prepared repository root after creating pipeline_runs/slurm.
# Usage: ORIGINAL_PROJECT ORIGINAL_GPU_RUN DATA_NPZ SCHEMA_JSON AGE_TARGET_CACHE
# The AGE cache must be persistent and outside the per-job output. A partial
# cache is never overwritten or redrawn. No training or AGE output clipping.

set -euo pipefail
set -o noclobber
umask 077

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || die "Submit with sbatch from a login shell; a Slurm allocation is required."
[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || die "Submit one job, not a job array."
[[ "${SLURM_CPUS_PER_TASK:-}" == 1 ]] || die "The historical GPU runtime requires exactly one requested CPU."
[[ -n "${SLURM_SUBMIT_DIR:-}" ]] || die "Submit from the repository root."
[[ $# -eq 5 ]] || die "Usage: ORIGINAL_PROJECT ORIGINAL_GPU_RUN DATA_NPZ SCHEMA_JSON AGE_TARGET_CACHE"

cd -- "$SLURM_SUBMIT_DIR"
REPO_ROOT="$(pwd -P)"
for REQUIRED_SOURCE in scripts/run_prototype2_age_guidance.py \
    scripts/prototype2_age_guidance.py scripts/prototype2_age_target.py \
    scripts/run_prototype2_guidance_sweep.py scripts/prototype2_gpu_replay_backend.py \
    scripts/run_prototype2_diagnostics.py scripts/run_prototype2_age_permutation.py \
    scripts/run_prototype2_age_guidance_comparison.py scripts/check_prototype2_age_guidance_workflow.py \
    scripts/prototype2_evaluation.py scripts/prototype2_relationship_checks.py \
    scripts/check_prototype2_rivanna_inputs.py; do
    [[ -r "$REQUIRED_SOURCE" ]] || die "Missing $REQUIRED_SOURCE; submit from the prepared repository root."
done
[[ -d "$1" && -d "$2" ]] || die "The original project and saved GPU run must exist."
[[ -r "$3" && -r "$4" ]] || die "The original data and schema must be readable."

GUIDANCE_PYTHON="${RAISE_GUIDANCE_PYTHON:-$HOME/.conda/envs/tabdiff-p2-gpu/bin/python}"
[[ -x "$GUIDANCE_PYTHON" ]] || die "Original GPU Python unavailable: $GUIDANCE_PYTHON"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
unset PYTHONPATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

RUN_OUT="$REPO_ROOT/pipeline_runs/age_guidance_${SLURM_JOB_ID}"
mkdir -p -- "$REPO_ROOT/pipeline_runs"
mkdir -- "$RUN_OUT" || die "Output already exists; preserve and inspect it: $RUN_OUT"
printf '*\n' > "$RUN_OUT/.gitignore"
on_exit() {
    EXIT_STATUS=$?
    if [[ "$EXIT_STATUS" -ne 0 ]]; then
        printf 'FAILED: frozen-B AGE pilot job=%s exit=%s\nPreserve all outputs and the AGE target cache. No automatic retry or redraw.\n' \
            "$SLURM_JOB_ID" "$EXIT_STATUS" > "$RUN_OUT/FAILED.txt"
    fi
}
trap on_exit EXIT

printf 'Separate frozen-B AGE pilot job=%s; output=%s\n' "$SLURM_JOB_ID" "$RUN_OUT"
printf 'GPU interpreter: %s\nPersistent AGE target cache: %s\n' "$GUIDANCE_PYTHON" "$5"
"$GUIDANCE_PYTHON" -u -B scripts/run_prototype2_age_guidance.py \
    --project-root "$1" --run-dir "$2" --data-npz "$3" --schema "$4" \
    --age-target-cache "$5" --out "$RUN_OUT/generation" \
    --acknowledge-trusted-checkpoint
[[ -r "$RUN_OUT/generation/COMPLETED.json" ]] || die "Generation returned without its completion marker."

"$GUIDANCE_PYTHON" -u -B scripts/run_prototype2_diagnostics.py \
    --data-npz "$3" --schema "$4" \
    --samples-manifest "$RUN_OUT/generation/sample_manifest.json" \
    --sample-rows 512 --shuffle-repeats 20 --real-real-repeats 20 \
    --seed 20261112 --out "$RUN_OUT/diagnostics"
"$GUIDANCE_PYTHON" -u -B scripts/run_prototype2_age_permutation.py \
    --data-npz "$3" --schema "$4" \
    --samples-manifest "$RUN_OUT/generation/sample_manifest.json" \
    --sample-rows 512 --permutation-repeats 20 --real-real-repeats 20 \
    --seed 20261112 --out "$RUN_OUT/age_permutation"
"$GUIDANCE_PYTHON" -u -B scripts/run_prototype2_age_guidance_comparison.py \
    --samples-manifest "$RUN_OUT/generation/sample_manifest.json" \
    --diagnostics "$RUN_OUT/diagnostics/diagnostics.json" \
    --age-permutation "$RUN_OUT/age_permutation/age_permutation.json" \
    --out "$RUN_OUT/age_comparison"

# BEGIN AGE POSTCHECKS AND PACKAGE
"$GUIDANCE_PYTHON" -B scripts/check_prototype2_age_guidance_workflow.py --out "$RUN_OUT"
REPORT_FILES=(
    completion_summary.json
    generation/COMPLETED.json generation/preflight.json generation/plan.json
    generation/replay.json generation/age_gates.json generation/age_target_receipt.json
    generation/source_provenance.json generation/results.json generation/summary.txt
    generation/sample_manifest.json
    diagnostics/diagnostics.json diagnostics/metrics_per_draw.csv
    diagnostics/age_bin_contributions.csv diagnostics/pair_cell_errors.csv
    diagnostics/matched_cell_changes.csv diagnostics/real_real_controls.csv diagnostics/README.txt
    age_permutation/age_permutation.json age_permutation/metrics_per_draw.csv
    age_permutation/real_real_controls.csv age_permutation/README.txt
    age_comparison/age_guidance_comparison.json age_comparison/metrics_per_draw.csv
    age_comparison/matched_changes.csv age_comparison/summary.csv age_comparison/README.txt
)
for REPORT_FILE in "${REPORT_FILES[@]}"; do
    [[ -f "$RUN_OUT/$REPORT_FILE" && ! -L "$RUN_OUT/$REPORT_FILE" ]] || die "Missing regular aggregate report: $REPORT_FILE"
done
[[ ! -e "$RUN_OUT/aggregate_reports.tar.gz" && ! -L "$RUN_OUT/aggregate_reports.tar.gz" ]] || die "Aggregate archive already exists."
tar -czf "$RUN_OUT/aggregate_reports.tar.gz" -C "$RUN_OUT" "${REPORT_FILES[@]}"
printf 'COMPLETED: frozen-B AGE pilot job=%s\n' "$SLURM_JOB_ID" > "$RUN_OUT/COMPLETED.txt"
printf 'Completed separate AGE workflow. Aggregate report archive: %s/aggregate_reports.tar.gz\n' "$RUN_OUT"
# END AGE POSTCHECKS AND PACKAGE
