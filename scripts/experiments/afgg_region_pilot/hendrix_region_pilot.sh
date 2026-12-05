#!/usr/bin/env bash
#SBATCH --job-name=afgg-region
#SBATCH --open-mode=append

set -euo pipefail

mode="${1:-}"
case "$mode" in
    inventory|locality|smoke|grid|summarize) ;;
    *) printf 'Usage: sbatch [resources] %s inventory|locality|smoke|grid|summarize\n' "$0" >&2; exit 2 ;;
esac
: "PILOT_CODE=${PILOT_CODE:?Export the absolute pilot code directory}"
: "PILOT_REPO=${PILOT_REPO:?Export the absolute ROTLSC checkout}"
: "PILOT_OUTPUT_ROOT=${PILOT_OUTPUT_ROOT:?Export a separate absolute output directory}"
: "PILOT_CONDA_EXE=${PILOT_CONDA_EXE:?Export the absolute Conda executable}"
: "HDBO_CONDA_ENV=${HDBO_CONDA_ENV:?Export the existing environment name}"
for directory in "$PILOT_CODE" "$PILOT_REPO" "$PILOT_OUTPUT_ROOT" "$PILOT_CONDA_EXE"; do
    [[ "$directory" == /* ]] || { printf 'Expected an absolute path: %s\n' "$directory" >&2; exit 2; }
done
cd "$PILOT_REPO"
test -r "$PILOT_CODE/run_pilot.py"
test -r src/hdbo_benchmark/solvers/afgg_seqflow.py

export PYTHONPATH="$PILOT_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python_cmd=("$PILOT_CONDA_EXE" run --no-capture-output -n "$HDBO_CONDA_ENV" python -u)
common=(--output-root "$PILOT_OUTPUT_ROOT" --capture-mode "${PILOT_CAPTURE_MODE:-replay}"
        --prefix-call-limit "${PILOT_PREFIX_CALL_LIMIT:-0}"
        --label-attempt-limit "${PILOT_LABEL_ATTEMPT_LIMIT:-${PILOT_LABEL_LIMIT:-40}}"
        --distinct-label-limit "${PILOT_DISTINCT_LABEL_LIMIT:-${PILOT_LABEL_LIMIT:-40}}"
        --diagnostic-seed "${PILOT_DIAGNOSTIC_SEED:-20261205}")
if [[ -n ${PILOT_INPUT_ROOT:-} ]]; then common+=(--input-root "$PILOT_INPUT_ROOT"); fi

filters=()
device=cpu
case "$mode" in
    inventory|summarize) stages=("$mode") ;;
    locality)
        stages=(capture locality)
        filters=(--tasks drd2_docking --seeds 1)
        device=cuda ;;
    smoke)
        stages=(capture propose label branches)
        filters=(--tasks drd2_docking --seeds 1)
        device=cuda ;;
    grid)
        index="${SLURM_ARRAY_TASK_ID:?Use --array=0-9 for grid}"
        [[ "$index" =~ ^[0-9]$ ]] || { printf 'Expected array index 0-9, got %s\n' "$index" >&2; exit 2; }
        tasks=(drd2_docking scaffold_hop)
        stages=(capture locality propose label branches)
        filters=(--tasks "${tasks[index / 5]}" --seeds "$((index % 5 + 1))")
        device=cuda ;;
esac

if [[ "$device" == cuda ]]; then
    : "AFGG_ROOT=${AFGG_ROOT:?Export the existing AFGG reference directory}"
    : "NFBO_ROOT=${NFBO_ROOT:?Export the existing NFBO directory}"
    "${python_cmd[@]}" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable on the allocated node"; print(torch.cuda.get_device_name())'
fi
printf 'AFGG region pilot | %s | job=%s array=%s retry=%s | %s\n' \
    "$mode" "${SLURM_JOB_ID:-local}" "${SLURM_ARRAY_TASK_ID:-none}" "${SLURM_RESTART_COUNT:-0}" "$PILOT_OUTPUT_ROOT"
exec "${python_cmd[@]}" "$PILOT_CODE/run_pilot.py" "${stages[@]}" "${common[@]}" --device "$device" "${filters[@]}"

