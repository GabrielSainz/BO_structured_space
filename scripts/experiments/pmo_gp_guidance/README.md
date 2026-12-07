# PMO GP and guidance pilot

Follow [the step-by-step Hendrix runbook](HENDRIX.md) to submit the CPU
Albuterol smoke, the five-task CPU study, and the paired DRD2 GPU job. Use a
fresh run directory for a new study and the same directory for stage
continuations and retries.

## Outputs

| File in the run directory | Contents |
| --- | --- |
| `bank.json`, `membership.csv`, `exclusions.csv`, `features.npy` | Frozen identities and order, 1-based CSV data rows, source and feature hashes, regional membership, panel-selection coverage and exclusions |
| `labels.sqlite3`, `label_events.csv`, `label_accounting.csv` | Resumable scores keyed by task, canonical isomeric SMILES and oracle provenance, with separate call, failure, zero and hit counts |
| `smoke/` | The 80-training, 20-test Albuterol check and its metrics |
| `main/heldout_by_fit.csv`, `main/heldout_aggregate.csv` | Per-fit and within-task Spearman, MAE, top-10 uplift, training-mean MAE, 90% observation-predictive coverage and width |
| `main/predictions.csv`, `main/fits/`, `main/labels.csv` | Per-identity predictions, intervals, nearest neighbors, ordered fit inputs and observed labels |
| `main/regional_by_fit.csv`, `main/cliff_*.csv`, `main/high_similarity_pairs.csv` | Within-panel results, high-similarity pairs, their denominators and the three largest qualifying examples per task |
| `guidance/drd2_docking/` | Verified checkpoint metadata, original and matched latent tensors, paired endpoints and ESS per level and candidate |
| `summary/heldout_spearman.png`, `summary/region_cliffs.csv`, `summary/guidance.csv` | Main figure and two summary tables |

`prepare` freezes the study without opening an oracle. The source's SMILES
and SELFIES columns determine eligibility, bank membership and panel membership.
`smoke` can prepare that design and score its 100 Albuterol identities.
`offline` reuses the successful smoke labels and scores the remaining fixed
identities through the validated poli/TDC SMILES boundary, using canonical
isomeric SMILES in the original maximization convention. It checks the
unit score range on each response and logs exceptions or out-of-range values.
A retry reuses committed scores and retries failed or interrupted entries.
An interrupted reservation identifies a call whose completion is unknown.
`summarize` rebuilds the reports from saved files.

The GP uses the released float64 trainer and folded Morgan count features.
Both methods' reported metrics use the intersection of valid labels and
predictions for their fit. CSV rows include missing IDs and hashes of the
evaluated ID sets. GP interval widths and MAE use original score units.
The figure's vertical bars show the range across training orders. The
300-label aggregate gives the paired GP minus 1-NN differences in Spearman,
MAE and top-10 uplift.

Each regional comparison uses a single GP fit per condition across all
selected panels, and each correlation uses that panel's 20 test members.
The allocation comparison requires 300 successful training labels in both
conditions and reports differences only on matching test IDs. The coverage
columns show how many of the 256 sampled centers qualified. Enriched cliff
counts sum within-panel pairs, and random-bank denominators appear separately.
Cliffs are gaps of at least 0.20 among binary-Tanimoto pairs at least 0.80.
These are oracle score gaps. A molecule can appear in multiple pairs.
The held-out GP gap audit requires five qualifying pairs with both endpoints
predicted by the same seed-1, budget-300 fit before reporting its mean gaps.

The guidance job uses ten incumbent starts at anchor weight 0.98. It
matches start tensors and actual Gaussian innovations across both arms,
uses the native bridge settings, and measures both endpoints with frozen GP
LogEI. The bridge's reference ESS output is an unnormalized mean across
candidates at each level. The audit derives ESS/64 from the actual per-start
weights and checks that every flat value is 1. Guidance uses zero PMO calls.
The reported endpoint shift measures model steering.

## Local checks

From the repository root in PowerShell, point `AFGG_ROOT` at the already
extracted release:

```powershell
$env:AFGG_ROOT = 'C:/path/to/extracted/afgg'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
conda run -n hdbo_benchmark python -m unittest tests.test_structure -v
conda run -n hdbo_benchmark python scripts/experiments/pmo_gp_guidance/test_pilot.py -v
```

The real local Albuterol smoke used 100 oracle calls, and a retry reused all
100 successful labels. The actual release had 19,994 eligible canonical
identities and six canonical identity mismatches. The densest of the 256
sampled centers had 18 qualifying neighbors. This falls short of the 39
required for a panel, so the real bank had zero enriched panels. The real
DRD2 seed-1 snapshot restored on CPU at evaluation 40, with its fitted GP,
acquisition threshold, prefix features, and original incumbent decode
verified. The regional allocation, native feature and posterior parity, and
matched bridge tests use fixtures. The five-task study and paired GPU
results require Hendrix. No cluster jobs were submitted during implementation.
