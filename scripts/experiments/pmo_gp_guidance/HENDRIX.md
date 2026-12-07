# PMO GP and paired-guidance pilot

This pilot keeps one locked GuacaMol bank and reuses an existing DRD2 classifier
checkpoint at the first stall. This runbook follows the
[regional pilot runbook](../afgg_region_pilot/HENDRIX.md). Submit from the
existing ROTLSC checkout. The CPU jobs use the released GuacaMol CSV and the
native GP code. The GPU job restores the fitted GP and the SeqFlow weights
from the specified capture.

## 1. Upload from Windows Git Bash

Connect through the KU network or VPN. Use your existing SSH alias or set
`PMO_LOGIN` to your configured Hendrix gateway login. Keep this terminal open
for retrieval.

```bash
set -e -o pipefail
PMO_LOGIN=hendrix
cd "$(git rev-parse --show-toplevel)"
PMO_LOCAL_CODE=scripts/experiments/pmo_gp_guidance
test -r "$PMO_LOCAL_CODE/run_pilot.py"
ssh "$PMO_LOGIN" hostname
PMO_RELEASE=$(ssh "$PMO_LOGIN" 'mkdir -p "$HOME/pmo-gp-guidance-runs" && mktemp -d "$HOME/pmo-gp-guidance-runs/pilot.XXXXXXXX"')
scp -r "$PMO_LOCAL_CODE" "$PMO_LOGIN:$PMO_RELEASE/"
printf 'Hendrix run directory %s\n' "$PMO_RELEASE"
ssh -t "$PMO_LOGIN" "export PMO_RELEASE=$(printf '%q' "$PMO_RELEASE"); exec bash -l"
```

## 2. Resolve the checkout and CPU inputs on Hendrix

Run the following blocks in the same gateway shell. The regional runtime is
imported from the existing checkout. If your previous pilot used a standalone
upload of that runtime, set `PMO_REGION_CODE` to its absolute directory.

```bash
set -e -o pipefail
export PMO_REPO="${PMO_REPO:-$HOME/ROTLSC}"
export PMO_CODE="$PMO_RELEASE/pmo_gp_guidance"
export PMO_RUN="$PMO_RELEASE/results"
cd "$PMO_REPO"
export PMO_REGION_CODE="${PMO_REGION_CODE:-$PMO_REPO/scripts/experiments/afgg_region_pilot}"
test -r "$PMO_REGION_CODE/pilot_runtime.py"
test -r src/hdbo_benchmark/solvers/afgg_seqflow.py

if ! command -v conda >/dev/null 2>&1 && type module >/dev/null 2>&1; then
    module load miniconda/24.5.0 || true
fi
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    read -r -p 'Absolute path to the existing conda.sh: ' PMO_CONDA_SH
    source "$PMO_CONDA_SH"
fi
export HDBO_CONDA_ENV="${HDBO_CONDA_ENV:-hdbo_benchmark}"
conda activate "$HDBO_CONDA_ENV"
export PMO_CONDA_EXE="${CONDA_EXE:-$(type -P conda)}"
export PYTHONPATH="$PMO_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if [[ -z ${AFGG_ROOT:-} ]]; then read -r -p 'Existing AFGG release directory (absolute): ' AFGG_ROOT; fi
export AFGG_ROOT
test -r "$AFGG_ROOT/data/guacamol_train_data_first_20k.csv"
test -r "$AFGG_ROOT/data/guacamol_vocab.json"
test -r "$AFGG_ROOT/afgg/bo_module.py"
test -r "$AFGG_ROOT/afgg/process_input.py"
test -r "$PMO_REPO/oracle/drd2_current.pkl"
mkdir -p "$PMO_RUN/logs"
python --version
python "$PMO_CODE/run_pilot.py" --help
cpu=(--ntasks=1 --cpus-per-task=1 --mem=8G)
gpu=(--ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:1)
launcher="$PMO_CODE/hendrix.sh"
pmo_submit() { sbatch --parsable --export=ALL --partition=gpu "$@" | cut -d';' -f1; }
```

## 3. Run the 100-molecule Albuterol smoke, then the five tasks

```bash
smoke_job=$(pmo_submit "${cpu[@]}" --time=00:30:00 --output="$PMO_RUN/logs/smoke-%j.log" "$launcher" smoke)
printf 'smoke\t%s\n' "$smoke_job" >> "$PMO_RUN/jobs.tsv"
squeue -j "$smoke_job"
sacct -j "$smoke_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
```

After the smoke reaches `COMPLETED` with exit code `0:0`, check the completion
JSON and accounting for 80 training and 20 locked test labels, 100 successful
labels on a fresh run, and the per-fit rows. Then submit the CPU offline job in
the same run directory. The Albuterol labels carry over.

```bash
tail -n 40 "$PMO_RUN/logs/smoke-$smoke_job.log"
cat "$PMO_RUN/smoke/completed.json" "$PMO_RUN/label_accounting.csv"
cat "$PMO_RUN/smoke/heldout_by_fit.csv"
offline_job=$(pmo_submit "${cpu[@]}" --time=04:00:00 --output="$PMO_RUN/logs/offline-%j.log" "$launcher" offline)
printf 'offline\t%s\n' "$offline_job" >> "$PMO_RUN/jobs.tsv"
squeue -j "$offline_job"
```

## 4. Submit the independent paired DRD2 GPU job

Use the DRD2 seed-1 `manifest.json` in the previous regional replay run,
under `results-replay/drd2_docking/seed-1/`. It must have a captured
`replay:20261205` entry. The entry points to `capture.json` and `snapshot.pt`
under `runs/`. Supply the archived manifest in place so its relative paths
resolve. The snapshot contains trusted pickle-backed RNG state from that run.
Use the same reference sources and NFBO weights recorded in the manifest.

```bash
if [[ -z ${NFBO_ROOT:-} ]]; then read -r -p 'Existing NFBO checkout (absolute): ' NFBO_ROOT; fi
if [[ -z ${PMO_SNAPSHOT_MANIFEST:-} ]]; then
    find "$HOME/afgg-region-runs" -path '*/results-replay/drd2_docking/seed-1/manifest.json' -print 2>/dev/null || true
    read -r -p 'DRD2 seed-1 regional replay manifest.json (absolute): ' PMO_SNAPSHOT_MANIFEST
fi
export NFBO_ROOT PMO_SNAPSHOT_MANIFEST
export AFGG_SEQFLOW_CKPT="${AFGG_SEQFLOW_CKPT:-$NFBO_ROOT/model_weight/seqflow_1.27M_3.pt}"
export PMO_CHECKPOINT_SELECTOR="${PMO_CHECKPOINT_SELECTOR:-replay:20261205}"
test -r "$PMO_SNAPSHOT_MANIFEST"
test -r "$AFGG_ROOT/afgg/seqflow_rollout.py"
test -r "$NFBO_ROOT/generative_model/model/seqflow/lstm_flow.py"
test -r "$AFGG_SEQFLOW_CKPT"
sha256sum "$AFGG_SEQFLOW_CKPT"

guide_job=$(pmo_submit "${gpu[@]}" --time=01:00:00 --output="$PMO_RUN/logs/guidance-%j.log" "$launcher" guidance)
printf 'guidance\t%s\n' "$guide_job" >> "$PMO_RUN/jobs.tsv"
squeue -j "$offline_job,$guide_job"
sacct -j "$offline_job,$guide_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
```

If a job fails, read its log before resubmitting to the same `PMO_RUN`. For
guidance, the status file gives the missing or mismatched checkpoint input.
Existing scores and completed offline fits are reusable on retry. The optional
scaffold-hop run uses the matching seed-1 manifest and `guidance scaffold_hop`
as the launcher arguments. The analysis can also be regenerated via a CPU
`summarize` job after the outputs exist.

## 5. Inspect and retrieve results

```bash
sacct -j "$smoke_job,$offline_job,$guide_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
tail -n 60 "$PMO_RUN/logs/offline-$offline_job.log"
tail -n 60 "$PMO_RUN/logs/guidance-$guide_job.log"
cat "$PMO_RUN/main/completed.json" "$PMO_RUN/guidance/drd2_docking/status.json"
ls -lh "$PMO_RUN/summary"
exit
```

Back in the original Windows Git Bash terminal:

```bash
PMO_REMOTE="$PMO_RELEASE/results"
PMO_DOWNLOAD="$PWD/results/pmo_gp_guidance/$(basename "$PMO_RELEASE")"
mkdir -p "$PMO_DOWNLOAD"
scp "$PMO_LOGIN:$PMO_REMOTE/summary/region_cliffs.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/summary/guidance.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/summary/heldout_spearman.png" "$PMO_DOWNLOAD/"
scp "$PMO_LOGIN:$PMO_REMOTE/main/heldout_by_fit.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/main/heldout_aggregate.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/main/cliff_examples.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/label_accounting.csv" "$PMO_DOWNLOAD/"
scp -r "$PMO_LOGIN:$PMO_REMOTE/logs" "$PMO_DOWNLOAD/"
scp "$PMO_LOGIN:$PMO_REMOTE/jobs.tsv" "$PMO_DOWNLOAD/"
```
