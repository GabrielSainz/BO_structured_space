# Hendrix runbook for the AFGG–SeqFlow regional decision pilot

The commands below and the launcher were checked with local Git Bash. The
verification record identifies which workloads actually ran. The Hendrix
gateway was unreachable from the verification session, so no Hendrix jobs
were submitted. The [DIKU Slurm guide](https://diku-dk.github.io/wiki/slurm-cluster)
describes gateway and compute-node access.

Use the CUDA-enabled Python 3.10 environment and the same AFGG, NFBO and cached
DRD2 classifier used for job 8701. The native status files list the archived
package versions, GPU and asset digests. The replay compares material protocol
and asset provenance, then verifies each archived input and feature row before
advancing the native history. A matching prefix under different software or
device settings has its own replay status. A divergence leaves a record with
the first difference and produces no diagnostic bank. For prospective capture,
the first-stall rule runs on the new observations and all prefix assay attempts
are charged to the separate cap.

### A. From the laptop, transfer just the new scripts and log in

Use **Git Bash on Windows**, from the local ROTLSC checkout. Connect to the KU network or KU VPN. With the existing SSH alias use `PILOT_LOGIN=hendrix`. Without that alias, enter the KU ID with `read -r -p 'KU ID: ' PILOT_KUID` and set `PILOT_LOGIN="$PILOT_KUID@hendrixgate.unicph.domain"` in place of the first line. The remote release directory below is new for each upload. Keep this local terminal open so its variables are available for result collection.

```bash
PILOT_LOGIN=hendrix
cd "$(git rev-parse --show-toplevel)"
PILOT_LOCAL_CODE=scripts/experiments/afgg_region_pilot
test -r "$PILOT_LOCAL_CODE/run_pilot.py" && test -r "$PILOT_LOCAL_CODE/hendrix_region_pilot.sh"
ssh "$PILOT_LOGIN" 'hostname'
PILOT_RELEASE=$(ssh "$PILOT_LOGIN" 'mkdir -p "$HOME/afgg-region-runs" && mktemp -d "$HOME/afgg-region-runs/pilot.XXXXXXXX"')
scp -r "$PILOT_LOCAL_CODE" "$PILOT_LOGIN:$PILOT_RELEASE/"
printf 'Hendrix run directory: %s\n' "$PILOT_RELEASE"
ssh -t "$PILOT_LOGIN" "export PILOT_RELEASE=$(printf '%q' "$PILOT_RELEASE"); exec bash -l"
```

### B. On the Hendrix gateway, activate the environment and resolve inputs

Run the next blocks in **the same gateway Bash shell**. Use absolute cluster paths when prompted. These commands reuse the original cluster checkout and its installed dependencies. Only the new release directory receives code, logs, labels and results. The renamed local snapshot and the original cluster array directory are both supported as history sources.

```bash
set -e -o pipefail
export PILOT_CODE="$PILOT_RELEASE/afgg_region_pilot"
if [[ -z ${PILOT_REPO:-} ]]; then read -r -p 'Existing Hendrix ROTLSC checkout (absolute path): ' PILOT_REPO; fi
cd "$PILOT_REPO"
export PILOT_REPO="$PWD"
test -r src/hdbo_benchmark/solvers/afgg_seqflow.py

if ! command -v conda >/dev/null 2>&1 && type module >/dev/null 2>&1; then
    module load miniconda/24.5.0 || true
fi
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    read -r -p 'Absolute path to the conda.sh used on Hendrix: ' PILOT_CONDA_SH
    source "$PILOT_CONDA_SH"
fi
export HDBO_CONDA_ENV="${HDBO_CONDA_ENV:-hdbo_benchmark}"
conda activate "$HDBO_CONDA_ENV"
export PILOT_CONDA_EXE="${CONDA_EXE:-$(type -P conda)}"
export PYTHONPATH="$PILOT_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
python --version
python "$PILOT_CODE/run_pilot.py" --help

if [[ -z ${PILOT_INPUT_ROOT:-} ]]; then
    for candidate in "$PILOT_REPO/results/afgg_seqflow/hendrix-8701-snapshot-20261204-085823" "$PILOT_REPO/results/afgg_seqflow/hendrix-8701"; do
        if [[ -d "$candidate" ]]; then PILOT_INPUT_ROOT="$candidate"; break; fi
    done
fi
if [[ -z ${PILOT_INPUT_ROOT:-} ]]; then
    read -r -p 'Absolute path to the full 8701 histories (Enter if collecting prospectively): ' PILOT_INPUT_ROOT
fi
export PILOT_INPUT_ROOT
if [[ -z ${AFGG_ROOT:-} ]]; then read -r -p 'AFGG reference checkout (absolute path): ' AFGG_ROOT; fi
if [[ -z ${NFBO_ROOT:-} ]]; then read -r -p 'NFBO checkout (absolute path): ' NFBO_ROOT; fi
export AFGG_ROOT NFBO_ROOT
export AFGG_SEQFLOW_CKPT="${AFGG_SEQFLOW_CKPT:-$NFBO_ROOT/model_weight/seqflow_1.27M_3.pt}"
test -r "$AFGG_ROOT/afgg/seqflow_rollout.py"
test -r "$NFBO_ROOT/generative_model/model/seqflow/lstm_flow.py"
test -r "$AFGG_SEQFLOW_CKPT"
test -r oracle/drd2_current.pkl
sha256sum "$AFGG_SEQFLOW_CKPT"
```

For archive replay the defaults below allow zero new prefix calls. If the archive is unavailable or replay diverges and you choose to collect new campaigns, set `export PILOT_CAPTURE_MODE=prospective PILOT_PREFIX_CALL_LIMIT=310` **before the following block**. The limit includes the ten initial observations, capture stops at the first qualifying stall, and the mode-specific output directory identifies new campaigns. The program must distinguish missing archived input in replay from intentional prospective collection. Run the zero-call inventory even if a prospective capture has only the stall export or no archive to inspect.

```bash
export PILOT_CAPTURE_MODE="${PILOT_CAPTURE_MODE:-replay}"
export PILOT_PREFIX_CALL_LIMIT="${PILOT_PREFIX_CALL_LIMIT:-0}"
export PILOT_LABEL_LIMIT=40
export PILOT_OUTPUT_ROOT="$PILOT_RELEASE/results-$PILOT_CAPTURE_MODE"
mkdir -p "$PILOT_OUTPUT_ROOT/logs"
printf '%s\n' "$PILOT_OUTPUT_ROOT" > "$PILOT_RELEASE/output-root.txt"
```

### C. Submit, inspect and expand

The CPU `inventory` job reads the ten target archives. The GPU `locality`
job captures or restores DRD2 seed 1 and audits three weights with zero endpoint
assays. The GPU `smoke` job reuses that capture for the fixed-weight bank and
eligible ten-assay branches. The GPU `grid` job adds both locality and bank
analysis for each seed. Array indices 0–4 select `drd2_docking` seeds 1–5.
Indices 5–9 select `scaffold_hop` seeds 1–5. The CPU `summarize` job writes
the eligible contrasts and counts unavailable comparisons.

The launcher uses absolute paths from the submission shell because Slurm may
spool it elsewhere. It limits BLAS threads to one, uses the existing offline
assets and checks CUDA on the compute node for GPU modes. The CPU modes run
without loading the NFBO model or a PMO oracle.

Use Bash on the gateway. The resource and time requests below are starting values. Adjust grid wall time from smoke accounting. A single partition is used here as in the repository's Hendrix examples. GPU resources are requested only for the stages that need them.

```bash
cpu=(--ntasks=1 --cpus-per-task=1 --mem=6G)
gpu=(--ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:1)
launcher="$PILOT_CODE/hendrix_region_pilot.sh"
region_submit() { sbatch --parsable --export=ALL --partition=gpu "$@" | cut -d';' -f1; }

inv_job=$(region_submit "${cpu[@]}" --time=00:30:00 --output="$PILOT_OUTPUT_ROOT/logs/inventory-%j.log" "$launcher" inventory)
loc_job=$(region_submit "${gpu[@]}" --time=02:00:00 --dependency="afterok:$inv_job" --output="$PILOT_OUTPUT_ROOT/logs/locality-%j.log" "$launcher" locality)
printf 'inventory\t%s\nlocality\t%s\n' "$inv_job" "$loc_job" >> "$PILOT_OUTPUT_ROOT/jobs.tsv"
squeue -u "$USER"
sacct -j "$inv_job,$loc_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Wait for the locality job to finish and inspect the log, manifest, and CSV.
A replay divergence completes with a scientific unavailability record. To use
a prospective capture, go back to B and set the prospective environment before
running C in its new output directory.

```bash
sacct -j "$inv_job,$loc_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 60 "$PILOT_OUTPUT_ROOT/logs/locality-$loc_job.log"
cat "$PILOT_OUTPUT_ROOT/drd2_docking/seed-1/locality.csv"
```
To run the assay-choice pilot, continue in the same shell. The dependencies
place the array after the smoke and the summary after the complete array. If
resuming later, verify the locality manifest and omit its old job dependency
from the smoke command. Smoke and array jobs for DRD2 seed 1 share the same
verified cache when their capture runtime matches.

```bash
smoke_job=$(region_submit "${gpu[@]}" --time=02:00:00 --dependency="afterok:$loc_job" --output="$PILOT_OUTPUT_ROOT/logs/smoke-%j.log" "$launcher" smoke)
grid_job=$(region_submit "${gpu[@]}" --array=0-9%2 --time=12:00:00 --dependency="afterok:$smoke_job" --output="$PILOT_OUTPUT_ROOT/logs/grid-%A_%a.log" "$launcher" grid)
sum_job=$(region_submit "${cpu[@]}" --time=00:30:00 --dependency="afterok:$grid_job" --output="$PILOT_OUTPUT_ROOT/logs/summary-%j.log" "$launcher" summarize)
printf 'smoke\t%s\ngrid\t%s\nsummary\t%s\n' "$smoke_job" "$grid_job" "$sum_job" >> "$PILOT_OUTPUT_ROOT/jobs.tsv"
squeue -u "$USER"
sacct -j "$smoke_job,$grid_job,$sum_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Once jobs have started, `tail -n 60 "$PILOT_OUTPUT_ROOT/logs/locality-$loc_job.log"` and `tail -n 60 "$PILOT_OUTPUT_ROOT/logs/grid-${grid_job}_0.log"` show one seed's progress. Inspect `jobs.tsv`, `sacct` exit codes and `summary/` after completion. If a single array task failed, wait for the other array tasks to finish. In the submission shell, retry that index against the same verified outputs. The example below retries index 6 (scaffold hopping, seed 2) and submits a replacement summary. Update the index to the actual failure.

```bash
retry_index=6
retry_job=$(region_submit "${gpu[@]}" --array="$retry_index" --time=12:00:00 --output="$PILOT_OUTPUT_ROOT/logs/retry-%A_%a.log" "$launcher" grid)
retry_sum=$(region_submit "${cpu[@]}" --time=00:30:00 --dependency="afterok:$retry_job" --output="$PILOT_OUTPUT_ROOT/logs/summary-%j.log" "$launcher" summarize)
printf 'retry-%s\t%s\nsummary-retry\t%s\n' "$retry_index" "$retry_job" "$retry_sum" >> "$PILOT_OUTPUT_ROOT/jobs.tsv"
```

### D. Collect the results on the laptop

After `summarize` completes, type `exit` to return to the original Git Bash terminal. Fetch the summary, submitted job IDs and logs. The full manifest, raw proposals, private label cache and branch paths stay available under the printed remote results path.

```bash
PILOT_REMOTE_RESULTS=$(ssh "$PILOT_LOGIN" "cat $(printf '%q' "$PILOT_RELEASE/output-root.txt")")
PILOT_DOWNLOAD="$PWD/afgg_region_downloads/$(basename "$PILOT_RELEASE")"
mkdir -p "$PILOT_DOWNLOAD"
scp -r "$PILOT_LOGIN:$PILOT_REMOTE_RESULTS/summary" "$PILOT_LOGIN:$PILOT_REMOTE_RESULTS/logs" "$PILOT_DOWNLOAD/"
scp "$PILOT_LOGIN:$PILOT_REMOTE_RESULTS/jobs.tsv" "$PILOT_DOWNLOAD/"
```

## Output and optional depth run

Each task and seed has one writer. The per-seed manifest records the configuration
keys, resolved paths, digests, Slurm submission details and retries. The
keyed run directory holds the capture and its frozen anchor tensors. Its
diagnostic subdirectory contains the raw endpoint audit, bank tensors, nominees
and branch paths. The top-level per-seed CSVs show the most recently run settings.
Read the keyed CSVs when combining multiple diagnostic seeds in one output root.
The label ledger stays in the capture directory. Treat that directory as trusted
when restoring its own saved Python and NumPy RNG state.

Inspect `capture.json` for the center identities, membership definition,
observed prefix and capture accounting. A missing C permits I-only locality and
a native audit. The bank comparison requires both regional nominees and 20 unique
clean molecules. Replayed prefix scores and branch reveals do not spend new
assays. Labels default to a 40-attempt and 40-distinct cap per captured
checkpoint. A process killed during a reserved assay can leave a reserved entry.
The attempt stays charged. A prospective prefix with an unresolved reservation
requires a new separately accounted campaign to proceed.

For a separate 5-versus-10 full-grid comparison, run this inside an allocated
CUDA compute shell after capture. Both settings use the native correlation
endpoints, with separately rediscretized grids. The diagnostic uses zero
endpoint labels and writes `depth.json` and `depth.csv`.

```bash
depth_input=()
if [[ -n ${PILOT_INPUT_ROOT:-} ]]; then depth_input=(--input-root "$PILOT_INPUT_ROOT"); fi
"$PILOT_CONDA_EXE" run --no-capture-output -n "$HDBO_CONDA_ENV" python -u \
    "$PILOT_CODE/run_pilot.py" locality --depth-ablation --device cuda \
    --capture-mode "$PILOT_CAPTURE_MODE" --output-root "$PILOT_OUTPUT_ROOT" \
    --diagnostic-seed "${PILOT_DIAGNOSTIC_SEED:-20261205}" \
    --tasks drd2_docking --seeds 1 "${depth_input[@]}"
```

Use the reported task means and the equal-weight task mean as exploratory
estimates. The uncertainty calculation treats seed trajectories as paired units.
For confirmation, reserve fresh seeds and match nonstall checkpoints on task,
evaluation time and incumbent score. A held-out upper bound below 0.01 would
rule out the proposed practical effect for that estimand.
