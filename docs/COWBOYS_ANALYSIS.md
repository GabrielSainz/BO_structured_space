# Read-only COWBOYS experiment report

From the repository root, use the Python 3.10 research environment:

```powershell
conda run -n hdbo_benchmark python scripts/analysis/analyze_cowboys.py --input-root results/cowboys/merged_20261121 --output-root reports/figures/analysis_cowboys/merged_20261121
```

This produces `report.md`, methods in `README.md`, inventory, tidy per-iteration
data, seed/task summaries, T00-T05 as CSV/HTML, thirteen core figures as PNG/PDF,
plot denominators and `diagnostics.json` with thresholds, validation and source
hashes. `insights.md` adds a plain-language selection walkthrough, metrics per
100 evaluations, and three figures under `figures/explainer/`: histograms of all
evaluated scores (including initialization), early/middle/late score distributions,
and actual versus predicted record wins per 100 evaluations. Histogram counts,
stage denominators and simple per-seed/task metrics are saved as additional CSVs.
Output must be outside the raw-results tree. No objective, optimizer,
GP fit, generative model or experiment is run. Repeated task/seed identities are
inventoried and excluded; use a narrower input root to select one attempt.

Repeat `--task NAME` or `--seed N` to filter. `--planned-steps` defaults to 300;
`--include-optional` adds exploratory diagnostics separately. The module entry
point is `python -m hdbo_benchmark.evaluation.cowboys_analysis`.

The report uses available independent seeds, sample SD, trailing 25-step windows
with ten valid observations, and no missing-value imputation. AUC is mean logged
best-so-far over a common observed horizon within each task, distinct from the
older exporter's initialization-inclusive trapezoidal AUC. Logged novelty is
retained with its original radius-3 count fingerprint. New structural metrics
use Morgan radius 2, 2048 bits, chirality off. Quality thresholds are retrospective
task-level percentiles, and diverse-hit counts are chronological greedy proxies.
GP diagnostics require aligned pre-evaluation predictions; unselected-candidate
selection scores never become observed objectives. Missing initial history
explicitly limits structural metrics to BO-selected molecules.

The generator-variety logs count distinct molecular identities from accepted
pCN moves, excluding rejected proposal decodings. Their cross-iteration novelty
memory differs from the oracle-evaluated history. The minimum 100 sampler steps
are attempted moves, not 100 distinct candidates. Selection scores the entire
eligible unevaluated pool with qLogEI and chooses one molecule. The saved top-10
ranking is a truncated diagnostic view, not a restriction on selection; the
untruncated eligible pool count is also available in the saved sampling metrics.

The November 21 merged working set contains mixed 10,000/50,000 sampling caps
and partial albuterol runs. The overall report is descriptive; configuration
summaries retain that distinction. Neither selected-point GP accuracy nor
novelty/error associations establish global accuracy or causal effects.

## Compare with saved AFGG runs

Run the same standalone report for AFGG with `--solver afgg_seqflow` and an
AFGG input root. Pass all five `--task` values to retain the original panel
layout when a snapshot is incomplete. Missing pairs appear in the inventory
and tasks without saved runs have empty panels.

```powershell
conda run -n hdbo_benchmark python -m hdbo_benchmark.evaluation.cowboys_analysis --solver afgg_seqflow --input-root results/afgg_seqflow/hendrix-8701-snapshot-20261201-092608 --output-root reports/figures/analysis_afgg/hendrix-8701-snapshot-20261201-092608 --task albuterol_similarity --task drd2_docking --task osimetrinib_mpo --task ranolazine_mpo --task scaffold_hop
```

Use the comparison entry point after extracting the raw AFGG checkpoint
families. It writes the same 13 core and three explanatory figures with both
methods, combined metric tables, and an inventory. Supply one attempt per
solver, task and seed, and repeat `--task` for the tasks to compare.

```powershell
conda run -n hdbo_benchmark python -m hdbo_benchmark.evaluation.method_comparison --cowboys-root results/cowboys/merged_20261121 --afgg-root results/afgg_seqflow/hendrix-8701-snapshot-20261201-092608 --output-root reports/figures/cowboys_vs_afgg/8701-preview --task albuterol_similarity --task drd2_docking
```

The main curves use the shared seed IDs that completed the planned budget in
both methods. The common-prefix table uses all shared seed IDs through the
shortest observed horizon. The initialization policy and generator differ by
method. Both methods use the archived COWBOYS task-specific quality cutoffs for
the descriptive hit and diversity metrics.

## Checks

Lightweight analysis checks (no oracle calls):

```powershell
conda run -n hdbo_benchmark python -m unittest tests.test_cowboys_analysis tests.test_structure -v
```
