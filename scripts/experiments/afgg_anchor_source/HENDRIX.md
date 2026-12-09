# AFGG source-first replay on Hendrix

Each pair starts at the same archived first stall. The first assay uses the
highest saved native LogEI among the original clean molecules with a contributing
draw from that arm's source. Both arms then refit the native Tanimoto GP and
maximize LogEI among the remaining molecules in the same locked 80-molecule
bank. A cached label consumes an assay position. The primary endpoint is the
I-first minus C-first gain at assay 50, relative to the archived best.

The original bank is defined by the manifest selector. The source nomination
includes complete draw lineage, even when a clean molecule's representative was
drawn from the other anchor. Endpoint similarities and direct readouts of the
saved latents are diagnostics. This is a fixed-bank pilot with five DRD2 and
three scaffold-hop comparisons. A consistent effect can motivate validation
on fresh checkpoints followed by a live-generator test. Similar endpoints can
still differ at lower budgets. A one-seed effect needs replication. The contrast
varies first-assay source only.

## 1. Transfer a fresh release from local Git Bash

Connect to the KU network or VPN. Use your configured SSH alias or set
`ANCHOR_LOGIN` to your usual login destination. Keep this terminal open for
the retrieval commands.

```bash
ANCHOR_LOGIN="${ANCHOR_LOGIN:-hendrix}"
cd "$(git rev-parse --show-toplevel)"
local_code=scripts/experiments/afgg_anchor_source
test -r "$local_code/run_replay.py" && test -r "$local_code/hendrix.sh"
ANCHOR_RELEASE=$(ssh "$ANCHOR_LOGIN" 'mkdir -p "$HOME/afgg-anchor-runs" && mktemp -d "$HOME/afgg-anchor-runs/source50.XXXXXXXX"')
test -n "$ANCHOR_RELEASE" && scp -r "$local_code" "$ANCHOR_LOGIN:$ANCHOR_RELEASE/"
ssh -t "$ANCHOR_LOGIN" "export ANCHOR_RELEASE=$(printf '%q' "$ANCHOR_RELEASE"); exec bash -l"
```

## 2. Activate the regional runtime on the gateway

The AFGG environment and asset defaults match the checkout's existing Hendrix
guidance runbook and the asset layout recorded by the regional manifests.
The local Hendrix runbook specifies `miniconda/24.5.0`. The DIKU guide documents
the `gpu` partition, generic and typed GPU requests, and array concurrency.
[DIKU Slurm guide](https://diku-dk.github.io/wiki/slurm-cluster)

Run the discovery command first. Then set `ANCHOR_INPUT` to one of the returned
paths or to your manifest map. Paste the setup block after the shell prompt
returns.

```bash
find "$HOME/afgg-region-runs" -type d -name results-replay -print
```

```bash
export ANCHOR_INPUT='/absolute/path/to/results-replay'
```

```bash
export ANCHOR_REPO="${ANCHOR_REPO:-$HOME/ROTLSC}"
export ANCHOR_CODE="$ANCHOR_RELEASE/afgg_anchor_source"
export ANCHOR_OUTPUT="$ANCHOR_RELEASE/results"
cd "$ANCHOR_REPO"
if ! command -v conda >/dev/null 2>&1; then module load miniconda/24.5.0; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
export HDBO_CONDA_ENV="${HDBO_CONDA_ENV:-hdbo_benchmark_afgg}"
conda activate "$HDBO_CONDA_ENV"
export ANCHOR_PYTHON="$(command -v python)"
export AFGG_ROOT="${AFGG_ROOT:-$HOME/afgg-smoke/afgg}"
export NFBO_ROOT="${NFBO_ROOT:-$HOME/afgg-smoke/NFBO}"
export AFGG_SEQFLOW_CKPT="${AFGG_SEQFLOW_CKPT:-$NFBO_ROOT/model_weight/seqflow_1.27M_3.pt}"
export ANCHOR_REGION_CODE="${ANCHOR_REGION_CODE:-$ANCHOR_REPO/scripts/experiments/afgg_region_pilot}"
export PYTHONPATH="$ANCHOR_REPO/src:$ANCHOR_REGION_CODE:$AFGG_ROOT:$NFBO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export ANCHOR_INPUT ANCHOR_SELECTOR="${ANCHOR_SELECTOR:-replay:20261205}"
mkdir -p "$ANCHOR_OUTPUT/logs"
test -r "$AFGG_SEQFLOW_CKPT" && test -r "$AFGG_ROOT/afgg/seqflow_rollout.py" &&
    test -r "$NFBO_ROOT/generative_model/model/seqflow/lstm_flow.py" &&
    test -r "$ANCHOR_REGION_CODE/pilot_runtime.py" && test -r oracle/drd2_current.pkl && test -e "$ANCHOR_INPUT"
"$ANCHOR_PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.version.cuda'
"$ANCHOR_PYTHON" "$ANCHOR_CODE/run_replay.py" --help
```

For a split archive, `ANCHOR_INPUT` can point to a JSON file with schema 1 and
a `manifests` object. Use one `task/seed` key per shard. Each value points to
its regional `manifest.json`, either absolutely or relative to the map. Include
the two planned scaffold-hop exclusions. Keep each manifest beside its `runs/`
directory. If the original native history lives elsewhere, set `ANCHOR_HISTORY`
to the directory containing the hash-matched status, history NPZ and iteration
sidecars. By default the driver tries the recorded path and the checkout's
relocated history snapshot. The selector links capture, snapshot, bank metadata,
bank tensors and cached labels. The ranking CSVs alone lack this state.

```json
{
  "schema": 1,
  "manifests": {
    "drd2_docking/1": "previous-release/results-replay/drd2_docking/seed-1/manifest.json",
    "scaffold_hop/1": "other-release/results-replay/scaffold_hop/seed-1/manifest.json"
  }
}
```

If inventory ran with a malformed archive path and wrote `release.json`, set
`ANCHOR_INPUT` correctly and use a fresh results directory in the same code
release. Keep the new output path for the smoke, array, summary and retrieval.

```bash
test -e "$ANCHOR_INPUT" &&
ANCHOR_OUTPUT=$(mktemp -d "$ANCHOR_RELEASE/results-retry.XXXXXXXX") &&
export ANCHOR_OUTPUT &&
mkdir -p "$ANCHOR_OUTPUT/logs" &&
printf 'Results directory: %s\n' "$ANCHOR_OUTPUT" &&
bash "$ANCHOR_CODE/hendrix.sh" inventory
```

## 3. Verify, then submit and monitor

The fixture runs the CLI through an interrupted and resumed 50-assay case with
synthetic scores. It uses no GPU, model assets, or PMO calls. Inventory verifies
the ten archival inputs and writes the frozen first choices before reading
endpoint labels. Check that indices `0–7` are eligible and that indices `8–9`
record `no_distinct_live_challenger`. The original sizes should sum to 352.

```bash
"$ANCHOR_PYTHON" "$ANCHOR_CODE/test_anchor_source.py" -v
bash "$ANCHOR_CODE/hendrix.sh" inventory
cat "$ANCHOR_OUTPUT/inventory.csv"
```

The wrapper dispatches `inventory`, `case` or `summarize` with fixed 50-assay
and 80-molecule settings. `case` reads its index from `SLURM_ARRAY_TASK_ID` and
resumes the existing shard. The following bounded GPU smoke locks the full bank
and stops at depth two in each arm. Its four assay positions and all generator
attempts stay charged to index 0. Exit `2:0` with `status=paused` and completed
depth 2 is the expected stop. Inspect the Slurm log and shard `progress.json`
before submitting the full array. A resumed shard requires the GPU model and
worker count recorded in its progress. Use the same typed GPU request for the
smoke and array. The example uses the L40S resource verified on Hendrix. Set
`ANCHOR_GPU_GRES` before the smoke to select another installed GPU type.

```bash
export ANCHOR_GPU_GRES="${ANCHOR_GPU_GRES:-gpu:l40s:1}"
smoke_job=$(sbatch --parsable --export=ALL,ANCHOR_STOP_AFTER_DEPTH=2 --partition=gpu \
    --gres="$ANCHOR_GPU_GRES" --ntasks=1 --cpus-per-task=4 --mem=16G --time=04:00:00 \
    --array=0 --output="$ANCHOR_OUTPUT/logs/smoke-%A_%a.log" "$ANCHOR_CODE/hendrix.sh" case)
smoke_job=${smoke_job%%;*}
printf '%s\n' "$smoke_job" > "$ANCHOR_OUTPUT/smoke-job-id.txt"
squeue -j "$smoke_job"
sacct -j "$smoke_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
tail -n 60 "$ANCHOR_OUTPUT/logs/smoke-${smoke_job}_0.log"
```

After the smoke stops, use its timing to size the array. This starts with four
hours per shard and runs at most two at once. The summary runs after all array
tasks exit, including failed tasks. Run these commands from the ROTLSC root.

```bash
unset ANCHOR_STOP_AFTER_DEPTH
array_job=$(sbatch --parsable --export=ALL --partition=gpu --gres="$ANCHOR_GPU_GRES" \
    --ntasks=1 --cpus-per-task=4 --mem=16G --time=04:00:00 --array=0-7%2 \
    --output="$ANCHOR_OUTPUT/logs/case-%A_%a.log" "$ANCHOR_CODE/hendrix.sh" case)
array_job=${array_job%%;*}
summary_job=$(sbatch --parsable --export=ALL --partition=gpu --ntasks=1 --cpus-per-task=1 \
    --mem=4G --time=00:20:00 --dependency="afterany:$array_job" \
    --output="$ANCHOR_OUTPUT/logs/summary-%j.log" "$ANCHOR_CODE/hendrix.sh" summarize)
summary_job=${summary_job%%;*}
printf '%s\n' "$array_job" "$summary_job" > "$ANCHOR_OUTPUT/job-ids.txt"
squeue -j "$array_job,$summary_job"
sacct -j "$array_job,$summary_job" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

```bash
cat "$ANCHOR_OUTPUT/task_summary.csv"
cat "$ANCHOR_OUTPUT/paired_gains.csv"
tail -n 60 "$ANCHOR_OUTPUT/logs/case-${array_job}_0.log"
```

## 4. Retry a shard in the same release

After the failed job stops, choose its index. Keep the same input, code,
configuration and output directory. The case checks the locked bank and detects
completed paths. If a resumed smoke shard reports different runtime settings,
look up the smoke node with `sacct -j "$smoke_job" --format=JobID,NodeList`
and the node's GPU resource with `scontrol show node <node>`. Set
`ANCHOR_RETRY_NODE` to that node and `ANCHOR_GPU_GRES` to its matching GPU
resource before retrying. A persisted score receipt finalizes its pending selection on
resume. A failed oracle call or a reservation without a receipt stays charged
and blocks that identity. Inspect its entry in `accounting.json` and the private
ledger. An unresolved score leaves the paired result incomplete. Ambiguous
generator attempts also stay charged to the source cap. The driver resumes with
the next planned draw and stops a shard that cannot reach 80 entries at the cap.

```bash
retry_index=6
unset ANCHOR_STOP_AFTER_DEPTH
retry_node_args=()
if [[ -n ${ANCHOR_RETRY_NODE:-} ]]; then retry_node_args=(--nodelist="$ANCHOR_RETRY_NODE"); fi
retry_job=$(sbatch --parsable --export=ALL --partition=gpu --gres="$ANCHOR_GPU_GRES" \
    --ntasks=1 --cpus-per-task=4 --mem=16G --time=04:00:00 --array="$retry_index" \
    "${retry_node_args[@]}" --output="$ANCHOR_OUTPUT/logs/retry-%A_%a.log" "$ANCHOR_CODE/hendrix.sh" case)
retry_job=${retry_job%%;*}
retry_summary=$(sbatch --parsable --export=ALL --partition=gpu --ntasks=1 --cpus-per-task=1 \
    --mem=4G --time=00:20:00 --dependency="afterany:$retry_job" \
    --output="$ANCHOR_OUTPUT/logs/summary-%j.log" "$ANCHOR_CODE/hendrix.sh" summarize)
retry_summary=${retry_summary%%;*}
printf '%s\n' "$retry_job" "$retry_summary" >> "$ANCHOR_OUTPUT/job-ids.txt"
sacct -j "$retry_job,$retry_summary" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Exit `0` includes completed shards and the two planned absent-challenger
exclusions. Exit `2` means an unavailable input, incomplete shard, or intentional
smoke pause. `paired_gains.csv` retains every seed at horizons 1, 5, 10, 25 and
50. The task summary uses the same complete pairs for both arms at each horizon
and sample SD with denominator `n−1`. A missing gain or SD is an empty field.
`paths.csv` includes completed positions. `accounting.json` includes unrevealed
commitments, timing, work counts and incomplete cases. The trajectory figure
appears once any pair completes at least one assay in both arms.

## 5. Retrieve results from local Git Bash

Type `exit` to leave the gateway and return to the original terminal. If you
created a retry directory for inventory, set `ANCHOR_REMOTE_RESULTS` in local
Git Bash to the full results path printed on the gateway.

```bash
local_results="$PWD/afgg_anchor_downloads/$(basename "$ANCHOR_RELEASE")"
mkdir -p "$local_results"
scp -r "$ANCHOR_LOGIN:${ANCHOR_REMOTE_RESULTS:-$ANCHOR_RELEASE/results}/." "$local_results/"
```

## Verification in this checkout

The local regional download supported all ten inventory rows, 352 verified
archived labels, eight eligible checkpoints and 327 planned added-bank entries.
The selector counted the DRD2 seed-1 bank once. Scaffold-hop seeds 4 and 5 were
planned exclusions. Inventory took 9.5 seconds. The native CPU restoration
passed for all eight eligible checkpoints in 289.6 seconds using the existing
Conda runtime and cached reference assets. DRD2 seed 5's challenger latent
decoded to a different canonical molecule, as in the regional locality audit.
The recorded slot and saved tensor define its proposal source.

Ten focused tests passed, including a reference Tanimoto GP reranking check, as
did three repository structure tests. Git Bash validated the wrapper and runbook
Bash blocks and exercised argument forwarding for the three stages.

The archive's oracle provenance records scikit-learn
1.2.2. The local runtime has 1.7.2, so the provenance guard rejects this
runtime for fresh assays. `--verify-only` checks the frozen native model and
feature mapping without extending the bank or calling PMO. Run it from ROTLSC
with the reference paths configured, after inventory. Use the same
`--history-root` override as inventory if the native archives were relocated.

```bash
"$ANCHOR_PYTHON" "$ANCHOR_CODE/run_replay.py" case --input-root "$ANCHOR_INPUT" \
    --output-root "$ANCHOR_OUTPUT" --selector "$ANCHOR_SELECTOR" --case-index 0 --verify-only --device cpu
```

Local verification used zero PMO calls. The Hendrix fixture and inventory
also passed, and the CUDA smoke paused at depth two in both branches. A generic
GPU request assigned a different model on resume and triggered the runtime
guard. The single-index retry used the smoke node and its L40S resource.
It reached depth 50 in both arms, and the replacement summary reported all
eight planned pairs complete.
