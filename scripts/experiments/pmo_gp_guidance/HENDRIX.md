# PMO GP and paired-guidance pilot

This pilot keeps one locked GuacaMol bank and reuses an existing DRD2 classifier
checkpoint at the first stall. This runbook follows the
[regional pilot runbook](../afgg_region_pilot/HENDRIX.md). Submit from the
existing ROTLSC checkout. The CPU jobs use the released GuacaMol CSV and the
native GP code. The GPU job restores the fitted GP and the SeqFlow weights
from the specified capture.

## 1. Upload from Windows Git Bash

Connect through the KU network or VPN. If you connect with a full
`user@hostname` login, first set `PMO_LOGIN='user@hostname'` in local Git
Bash. Otherwise the block uses the `hendrix` SSH alias. If SSH reports a
changed host key, confirm the expected fingerprint with cluster support
before updating the stored key.

Keep this terminal open for retrieval. Copy the block as shown without
adding backslashes. The final command leaves you at the Hendrix prompt.
Continue with section 2 there.

### Optional encrypted password file

From the local ROTLSC checkout in **Windows PowerShell**, run this once and
type the password at the hidden prompt. Run it again when the password changes.

```powershell
& .\scripts\experiments\pmo_gp_guidance\hendrix_password.ps1 -Save
```

Windows protects the file for your Windows account on this computer.
It is saved under `%LOCALAPPDATA%\ROTLSC\hendrix.password.dpapi`, outside
the checkout. Git also ignores any `*.password.dpapi` copies. In **local
Git Bash**, set your full gateway login and opt in before running the upload
block. Replace `your-ku-id` with your own login.

```bash
PMO_LOGIN='your-ku-id@hendrixgate.unicph.domain'
PMO_USE_SAVED_PASSWORD=1
```

The saved-password option requires an already trusted gateway host key.
To use the interactive password prompt again, run `unset PMO_USE_SAVED_PASSWORD`.

### Upload and connect

```bash
PMO_LOGIN="${PMO_LOGIN:-hendrix}"
pmo_auth() {
    local program=$1
    shift
    if [[ ${PMO_USE_SAVED_PASSWORD:-0} != 1 ]]; then
        "$program" "$@"
        return
    fi
    if [[ "$PMO_LOGIN" != ?*@hendrixgate.unicph.domain ]]; then
        printf 'Saved-password mode requires your full Hendrix gateway login.\n' >&2
        return 1
    fi
    SSH_ASKPASS="$PMO_ASKPASS" SSH_ASKPASS_REQUIRE=force \
        PMO_EXPECTED_PASSWORD_PROMPT="$PMO_LOGIN's password:" \
        "$program" -o StrictHostKeyChecking=yes -o NumberOfPasswordPrompts=1 "$@"
}
pmo_connect() {
    local repo
    repo=$(git rev-parse --show-toplevel) || { printf 'Open Git Bash in your local ROTLSC checkout.\n' >&2; return 1; }
    cd "$repo" || return 1
    PMO_LOCAL_CODE=scripts/experiments/pmo_gp_guidance
    if [[ ! -r "$PMO_LOCAL_CODE/run_pilot.py" ]]; then
        printf 'Pilot scripts are missing from %s\n' "$repo/$PMO_LOCAL_CODE" >&2
        return 1
    fi
    PMO_ASKPASS="$repo/$PMO_LOCAL_CODE/hendrix_askpass.sh"
    PMO_RELEASE=$(pmo_auth ssh "$PMO_LOGIN" '
        base="$HOME/pmo-gp-guidance-runs"
        mkdir -p "$base" &&
        release=$(mktemp -d "$base/pilot.XXXXXXXX") &&
        mkdir "$release/pmo_gp_guidance" &&
        printf "%s\n" "$release"
    ') || return 1
    pmo_auth scp "$PMO_LOCAL_CODE/"*.py "$PMO_LOCAL_CODE/hendrix.sh" "$PMO_LOGIN:$PMO_RELEASE/pmo_gp_guidance/" || return 1
    printf 'Hendrix run directory %s\n' "$PMO_RELEASE"
    pmo_auth ssh -t "$PMO_LOGIN" "export PMO_RELEASE=$(printf '%q' "$PMO_RELEASE"); exec bash -l"
}
pmo_connect || printf 'Still in local Git Bash. Check the message above before retrying.\n' >&2
```

## 2. Resolve the checkout and CPU inputs on Hendrix

Run the following blocks in the same gateway shell. The regional runtime is
imported from the existing checkout. If your previous pilot used a standalone
upload of that runtime, set `PMO_REGION_CODE` to its absolute directory.

If the SSH session closes after the upload, reconnect from the same local
Git Bash terminal and keep the existing release:

```bash
pmo_auth ssh -t "$PMO_LOGIN" "export PMO_RELEASE=$(printf '%q' "$PMO_RELEASE"); exec bash -l"
```

In the Hendrix shell, paste this whole setup block. It checks the reference
location used by the earlier pilot, then looks for the released CSV under
your Hendrix home directory if needed. If you correct a path after a setup
error, run `pmo_setup` again in the same shell.

```bash
set +e
set -o pipefail
pmo_setup() {
    local path conda_base conda_sh
    local csv='data/guacamol_train_data_first_20k.csv'
    local -a candidates
    if [[ -z ${PMO_RELEASE:-} ]]; then
        printf 'PMO_RELEASE is missing. Reconnect using the command above.\n' >&2
        return 1
    fi
    export PMO_REPO="${PMO_REPO:-$HOME/ROTLSC}"
    export PMO_CODE="$PMO_RELEASE/pmo_gp_guidance"
    export PMO_RUN="$PMO_RELEASE/results"
    cd "$PMO_REPO" || return 1
    export PMO_REGION_CODE="${PMO_REGION_CODE:-$PMO_REPO/scripts/experiments/afgg_region_pilot}"

    if [[ -z ${AFGG_ROOT:-} && -r "$HOME/afgg-smoke/afgg/$csv" ]]; then
        AFGG_ROOT="$HOME/afgg-smoke/afgg"
    fi
    if [[ -z ${AFGG_ROOT:-} ]]; then
        mapfile -t candidates < <(find "$HOME" -maxdepth 6 -name "${csv##*/}" -print 2>/dev/null)
        if (( ${#candidates[@]} == 1 )); then
            AFGG_ROOT=${candidates[0]%/"$csv"}
        else
            for path in "${candidates[@]}"; do printf 'Found reference directory: %s\n' "${path%/"$csv"}"; done
            read -r -p 'Existing AFGG release directory (absolute): ' AFGG_ROOT || return 1
        fi
    fi
    export AFGG_ROOT
    for path in "$PMO_CODE/run_pilot.py" "$PMO_REGION_CODE/pilot_runtime.py" \
                src/hdbo_benchmark/solvers/afgg_seqflow.py "$PMO_REPO/oracle/drd2_current.pkl" \
                "$AFGG_ROOT/$csv" "$AFGG_ROOT/data/guacamol_vocab.json" \
                "$AFGG_ROOT/afgg/bo_module.py" "$AFGG_ROOT/afgg/process_input.py"; do
        if [[ ! -r "$path" ]]; then
            printf 'Missing or unreadable: %s\n' "$path" >&2
            return 1
        fi
    done
    printf 'Using AFGG reference at %s\n' "$AFGG_ROOT"

    if ! command -v conda >/dev/null 2>&1 && type module >/dev/null 2>&1; then
        module load miniconda/24.5.0 || true
    fi
    if command -v conda >/dev/null 2>&1; then
        conda_base=$(conda info --base) || return 1
        conda_sh="$conda_base/etc/profile.d/conda.sh"
    else
        read -r -p 'Absolute path to the existing conda.sh: ' conda_sh || return 1
    fi
    source "$conda_sh" || return 1
    export HDBO_CONDA_ENV="${HDBO_CONDA_ENV:-hdbo_benchmark}"
    conda activate "$HDBO_CONDA_ENV" || return 1
    export PMO_CONDA_EXE="${CONDA_EXE:-$(type -P conda)}"
    export PYTHONPATH="$PMO_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1

    mkdir -p "$PMO_RUN/logs" || return 1
    python --version && python "$PMO_CODE/run_pilot.py" --help || return 1
    cpu=(--ntasks=1 --cpus-per-task=1 --mem=8G)
    gpu=(--ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:1)
    launcher="$PMO_CODE/hendrix.sh"
    printf 'Setup complete. Continue with section 3.\n'
}
pmo_submit() { sbatch --parsable --export=ALL --partition=gpu "$@" | cut -d';' -f1; }
pmo_setup || printf 'Setup stopped. Correct the path or error above, then run pmo_setup again.\n' >&2
```

## 3. Run the 100-molecule Albuterol smoke, then the five tasks

```bash
smoke_job=$(pmo_submit "${cpu[@]}" --time=00:30:00 --output="$PMO_RUN/logs/smoke-%j.log" "$launcher" smoke)
printf 'smoke\t%s\n' "$smoke_job" >> "$PMO_RUN/jobs.tsv"
squeue -j "$smoke_job"
sacct -X -S "$(date -r "$PMO_RELEASE" +%F)" -u "$USER" -j "$smoke_job" --format=JobIDRaw,JobName,State,ExitCode,Submit,Elapsed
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
The guidance job defaults to `hdbo_benchmark_afgg`, which has a CUDA build
of PyTorch in the existing Hendrix setup. If you use another CUDA-enabled
environment, set `PMO_GUIDANCE_CONDA_ENV` before pasting the block. The
block checks the PyTorch build on the gateway before submitting.

The block uses the previous pilot's NFBO path if available and selects the
DRD2 manifest automatically when there is exactly one match. If it lists
multiple matches, export `PMO_SNAPSHOT_MANIFEST` with the full path you want
and run `pmo_submit_guidance` again. You can also set `NFBO_ROOT` to an
absolute checkout path before running the block.
If an earlier paste put commands into a path variable or set
`PMO_SNAPSHOT_MANIFEST` to just `manifest.json`, clear the stale values with
`unset NFBO_ROOT PMO_SNAPSHOT_MANIFEST AFGG_SEQFLOW_CKPT` before using
autodiscovery.

```bash
pmo_submit_guidance() {
    local name path
    local guidance_env="${PMO_GUIDANCE_CONDA_ENV:-hdbo_benchmark_afgg}"
    local -a candidates
    export NFBO_ROOT="${NFBO_ROOT:-$HOME/afgg-smoke/NFBO}"
    if [[ -z ${PMO_SNAPSHOT_MANIFEST:-} ]]; then
        mapfile -t candidates < <(
            find "$HOME/afgg-region-runs" -path '*/results-replay/drd2_docking/seed-1/manifest.json' -print 2>/dev/null
        )
        if (( ${#candidates[@]} != 1 )); then
            for path in "${candidates[@]}"; do printf 'Found DRD2 manifest: %s\n' "$path"; done
            printf 'Set PMO_SNAPSHOT_MANIFEST to the absolute path of the matching DRD2 seed-1 manifest.\n' >&2
            return 1
        fi
        PMO_SNAPSHOT_MANIFEST=${candidates[0]}
    fi
    export PMO_SNAPSHOT_MANIFEST
    export AFGG_SEQFLOW_CKPT="${AFGG_SEQFLOW_CKPT:-$NFBO_ROOT/model_weight/seqflow_1.27M_3.pt}"
    export PMO_CHECKPOINT_SELECTOR="${PMO_CHECKPOINT_SELECTOR:-replay:20261205}"
    for name in NFBO_ROOT PMO_SNAPSHOT_MANIFEST AFGG_SEQFLOW_CKPT; do
        path=${!name}
        if [[ "$path" != /* || "$path" == *$'\r'* || "$path" == *$'\n'* ]]; then
            printf '%s must contain a single absolute path. Clear or correct it before retrying.\n' "$name" >&2
            return 1
        fi
    done
    for path in "$PMO_SNAPSHOT_MANIFEST" "$AFGG_ROOT/afgg/seqflow_rollout.py" \
                "$NFBO_ROOT/generative_model/model/seqflow/lstm_flow.py" "$AFGG_SEQFLOW_CKPT"; do
        if [[ "$path" != /* || "$path" == *$'\r'* || "$path" == *$'\n'* || ! -r "$path" ]]; then
            printf 'Expected a readable absolute file path, got %q\n' "$path" >&2
            return 1
        fi
    done
    sha256sum "$AFGG_SEQFLOW_CKPT" || return 1
    "$PMO_CONDA_EXE" run --no-capture-output -n "$guidance_env" python -c '
import torch
if torch.version.cuda is None:
    raise SystemExit("Select a CUDA-enabled environment via PMO_GUIDANCE_CONDA_ENV.")
print(f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}")
' || return 1
    guide_job=$(HDBO_CONDA_ENV="$guidance_env" pmo_submit "${gpu[@]}" --time=01:00:00 --output="$PMO_RUN/logs/guidance-%j.log" "$launcher" guidance) || return 1
    printf 'guidance\t%s\n' "$guide_job" >> "$PMO_RUN/jobs.tsv"
    squeue -j "$guide_job"
}
pmo_submit_guidance || printf 'Check the error above and jobs.tsv before retrying.\n' >&2
```

If a job fails, read its job-specific log before resubmitting to the same
`PMO_RUN`. The guidance status file may still describe a previous attempt
until the new job starts the Python runner.
Existing scores and completed offline fits are reusable on retry. The optional
scaffold-hop run uses the matching seed-1 manifest and `guidance scaffold_hop`
as the launcher arguments. If the run saved `guidance/drd2_docking/paired.json`
and failed while writing the summary, rebuild the reports with a CPU job:

```bash
summary_job=$(HDBO_CONDA_ENV=hdbo_benchmark pmo_submit "${cpu[@]}" --time=00:10:00 --output="$PMO_RUN/logs/summary-%j.log" "$launcher" summarize) &&
printf 'summary\t%s\n' "$summary_job" >> "$PMO_RUN/jobs.tsv"
```

## 5. Inspect and retrieve results

```bash
sacct -X -S "$(date -r "$PMO_RELEASE" +%F)" -u "$USER" -j "$smoke_job,$offline_job,$guide_job" --format=JobIDRaw,JobName,State,ExitCode,Submit,Elapsed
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
pmo_auth scp "$PMO_LOGIN:$PMO_REMOTE/summary/region_cliffs.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/summary/guidance.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/summary/heldout_spearman.png" "$PMO_DOWNLOAD/"
pmo_auth scp "$PMO_LOGIN:$PMO_REMOTE/main/heldout_by_fit.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/main/heldout_aggregate.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/main/cliff_examples.csv" \
    "$PMO_LOGIN:$PMO_REMOTE/label_accounting.csv" "$PMO_DOWNLOAD/"
pmo_auth scp -r "$PMO_LOGIN:$PMO_REMOTE/logs" "$PMO_DOWNLOAD/"
pmo_auth scp "$PMO_LOGIN:$PMO_REMOTE/jobs.tsv" "$PMO_DOWNLOAD/"
```
