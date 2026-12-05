# AFGG–SeqFlow regional pilot handoff

The implementation lives entirely in this directory. The working tree was clean
at the start on `refactor/agent-repo` at
`62d8dd4f2977d956290bdcd8933f2369af3e3a5c`. The eight inspected solver,
runner, launcher, documentation and evaluation files matched the public
`6267cfbea911aae621df3753d942365065cbed08` versions after ignoring line endings.
The final workspace check found every new path under this directory.

- `run_pilot.py` runs the seven pilot stages. `pilot_data.py` handles artifacts and
  molecular definitions, `pilot_runtime.py` handles native state and controlled generation,
  and `pilot_analysis.py` handles the clean bank, label ledger, fixed-bank forks and estimates.
- `test_region_pilot.py` contains the focused tests. `hendrix_region_pilot.sh`
  is the new Slurm entry point. `HENDRIX.md` includes the commands below
  and descriptions of stage outputs, accounting and the optional depth run.

## Local verification, 5 December 2026

| Check | Result |
| --- | --- |
| 8701 archive inventory | 10/10 first stalls, nine low-contact checkpoints and zero oracle calls. A near-incumbent molecule appeared in one ranked list, at rank 2 for scaffold-hop seed 5. None of the ten selected molecules was near the stall incumbent. DRD2 seed 1 stalled at assay 40 with 0/20 comparable near-incumbent observations. |
| DRD2 seed 1 archive replay on CPU | Initial molecule 2 differed from the CUDA archive. Zero archive scores were released and zero real assays were called. No checkpoint entered replay analysis. |
| DRD2 seed 1 prospective on CPU | Two separate verification attempts scored ten initial molecules each. The 40-assay-cap attempt was stopped during its first native proposal. The 10-assay-cap verification exited at its cap and reported no observed stall. There were 20 total prefix assay calls, zero real endpoint calls and no completed scientific branches. |
| Mock locality and fixed-bank fixture | 60 mock endpoint records and zero locality labels. Both sources yielded 2/10, 4/10 and 3/10 mock analogues at weights 0.80, 0.95 and 0.98. The 40-member clean bank supported all three policies and 30 reveals. The retry reused all 40 mock labels. I and pooled agreed on assay 1 and finished at 0.22. C finished at 0.82. |
| Automated checks | 14 focused tests and three repository structure checks passed. The focused set includes the original reference bridge on a small mock flow and exact acquisition agreement after restoring a fitted reference GP. A standalone copy ran inventory with the original checkout on `PYTHONPATH`. |
| Launcher and runbook | Git Bash syntax checks passed for the launcher and every command block. Local Conda stubs exercised all five launcher modes and both task mappings. Neither the SSH alias nor the gateway hostname resolved. Zero jobs were submitted on Hendrix. |

The CPU verification yielded no real controlled-bank analogue measurements or
ten-assay effect estimates. The five-versus-ten full-grid depth ablation is
available on demand. A partial bridge, the lookahead policy and a fresh-pool
fork are follow-on experiments.

The local outputs are in the system temporary directory under
`afgg-region-final-40393ee4` (inventory), `afgg-region-replay-e76d9b86`
(replay), `afgg-region-prospective-a68a2d95` (stopped prospective),
`afgg-region-initial-5f823fe6` (10-call cap) and `afgg-region-mock-cffb6156`
(mock fixture).

## Copy-ready local-to-Hendrix commands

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
