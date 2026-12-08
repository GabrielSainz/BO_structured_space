#!/usr/bin/env bash
set -euo pipefail

stage=${1:?expected inventory, case or summarize}
case "$stage" in
    inventory|case|summarize) ;;
    *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
esac
if [[ -n ${ANCHOR_REPO:-} ]]; then cd "$ANCHOR_REPO"; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
args=(--input-root "$ANCHOR_INPUT" --output-root "$ANCHOR_OUTPUT"
      --selector "$ANCHOR_SELECTOR" --steps-per-arm 50 --bank-size 80)
if [[ -n ${ANCHOR_HISTORY:-} ]]; then args+=(--history-root "$ANCHOR_HISTORY"); fi
if [[ $stage == case ]]; then
    args+=(--case-index "${SLURM_ARRAY_TASK_ID:?missing array index}" --resume)
    if [[ -n ${ANCHOR_STOP_AFTER_DEPTH:-} ]]; then args+=(--stop-after-depth "$ANCHOR_STOP_AFTER_DEPTH"); fi
fi
exec "$ANCHOR_PYTHON" -u "$ANCHOR_CODE/run_replay.py" "$stage" "${args[@]}"
