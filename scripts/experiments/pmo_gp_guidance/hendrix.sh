#!/usr/bin/env bash
#SBATCH --job-name=pmo-gp-guidance
#SBATCH --open-mode=append

set -euo pipefail

: "${PMO_REPO:?Export the existing ROTLSC checkout}"
: "${PMO_CODE:?Export the uploaded pilot directory}"
: "${PMO_RUN:?Export the separate output directory}"
: "${PMO_CONDA_EXE:?Export the absolute Conda executable}"
: "${HDBO_CONDA_ENV:?Export the existing environment name}"
for path in "$PMO_REPO" "$PMO_CODE" "$PMO_RUN" "$PMO_CONDA_EXE"; do
    [[ "$path" == /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done
cd "$PMO_REPO"
export PYTHONPATH="$PMO_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "${1:-}" in
    smoke|offline) stages=("$1") ;;
    summarize) stages=(summarize) ;;
    guidance)
        task="${2:-drd2_docking}"
        : "${PMO_SNAPSHOT_MANIFEST:?Export the regional pilot seed-1 manifest}"
        stages=(guidance --device cuda --checkpoint-manifest "$PMO_SNAPSHOT_MANIFEST"
                --selector "${PMO_CHECKPOINT_SELECTOR:-replay:20261205}" --task "$task")
        ;;
    *) printf 'Usage: %s smoke|offline|guidance [task]|summarize\n' "$0" >&2; exit 2 ;;
esac
printf 'PMO pilot %s | Slurm job %s\n' "$1" "${SLURM_JOB_ID:-local}"
exec "$PMO_CONDA_EXE" run --no-capture-output -n "$HDBO_CONDA_ENV" python -u \
    "$PMO_CODE/run_pilot.py" --run-dir "$PMO_RUN" "${stages[@]}"
