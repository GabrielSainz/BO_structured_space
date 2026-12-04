"""Describe first stalls in saved batch-one AFGG logs, using recorded assays only."""

import argparse
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from rdkit import DataStructs

from .cowboys_analysis import TITLES, chemistry, load_run
from .metric_io import digest_file, display_path, io_path, write_json
from .molecular_metrics import FINGERPRINT


POLICY = "afgg_seqflow"
LOOKBACK, FOLLOWUP, MIN_ASSAYS = 20, 10, 40
STALL_GAIN, NEAR = Decimal("0.01"), 0.50
ARCHIVE_SIZE, ARCHIVE_DRAWS, RNG_SEED = 20, 100, 20261204
PLANNED_BO = 300
PRE, POST = "trailing_20", "next_10"


def first_stall(best, first_t):
    # t counts observations, while best is indexed from the first observation.
    for t in range(max(first_t, LOOKBACK + 1), len(best) + 1):
        gain = Decimal(str(best[t - 1])) - Decimal(str(best[t - LOOKBACK - 1]))
        if gain < STALL_GAIN:
            return t
    return None


def similarity(left, right):
    return DataStructs.TanimotoSimilarity(left, right) if left is not None and right is not None else None


def majority(values):
    near = sum(value is not None and value >= NEAR for value in values)
    far = sum(value is not None and value < NEAR for value in values)
    if near > len(values) / 2:
        return "near"
    if far > len(values) / 2:
        return "far"
    return "mixed" if near + far == len(values) else "uncertain"


def classify(followup, gain, pre_majority, post_majority, record_location):
    if followup < FOLLOWUP:
        return "Incomplete follow-up"
    if gain > 0:
        if pre_majority == "near" and record_location == "near":
            return "Nearby refinement"
        return "Other record in 10"
    if pre_majority == post_majority == "near":
        return "Local stall"
    if pre_majority == post_majority == "far":
        return "Remote stall"
    return "No gain, mixed or shifted"


def summarize_run(run):
    inv = run["inventory"]
    initial, bo = run["initial"], run["rows"]
    n_initial = inv["initial_history_size"]
    if not inv["supported"] or run["errors"] or run["history_structures"] is None or len(initial) != n_initial:
        raise ValueError(f"Unvalidated or missing chronological history for {inv['task']} seed {inv['seed']}: {run['errors']}")

    scores = np.array([y for _, y, _, _ in initial] + [r["raw_y"] for r in bo], dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError(f"Incomplete scores for {inv['task']} seed {inv['seed']}")
    best = np.maximum.accumulate(scores)
    smiles = [key for key, _, _, _ in initial] + [r["canonical_smiles"] for r in bo]
    # Fingerprint the evaluated structures directly, before any SMILES round-trip.
    fps = [chemistry(structure)[1] for structure in run["history_structures"]]
    identity = {"task": inv["task"], "policy": inv["solver_name"], "seed": inv["seed"]}
    row = {**identity, "run_status": inv["status"], "observed_evaluations": len(scores),
           "observed_bo_steps": len(bo), "full_budget": not inv["incomplete"], "final_best": best[-1],
           "status_file": inv["status_file"]}
    for label, floor in (("strictly_after_40", MIN_ASSAYS + 1), ("40_bo_steps", MIN_ASSAYS + n_initial)):
        alternative = first_stall(best, floor)
        row[f"checkpoint_at_{label}"] = alternative
        row[f"gain_10_at_{label}"] = (best[alternative + FOLLOWUP - 1] - best[alternative - 1]
                                      if alternative is not None and alternative + FOLLOWUP <= len(best) else None)
    t = first_stall(best, MIN_ASSAYS)
    if t is None:
        return {**row, "checkpoint_evaluation": None, "category": "No observed stall"}, []

    incumbent = int(np.argmax(scores[:t]))  # Earliest evaluation wins a score tie.
    start, stop = t - LOOKBACK, min(t + FOLLOWUP, len(scores))
    pre = [similarity(fp, fps[incumbent]) for fp in fps[start:t]]
    post = [similarity(fp, fps[incumbent]) for fp in fps[t:stop]]
    gain = best[stop - 1] - best[t - 1]
    record = next((i for i in range(t, len(scores)) if scores[i] > best[t - 1]), None)
    record_sim = similarity(fps[record], fps[incumbent]) if record is not None else None
    record_location = ("none observed" if record is None else "unclassified" if record_sim is None
                       else "near" if record_sim >= NEAR else "far")
    pre_majority, post_majority = majority(pre), majority(post)
    category = classify(stop - t, gain, pre_majority, post_majority, record_location)
    result = {**row, "checkpoint_evaluation": t, "checkpoint_bo_step": t - n_initial,
              "incumbent_evaluation": incumbent + 1, "incumbent_smiles": smiles[incumbent],
              "incumbent_score": best[t - 1], "gain_trailing_20": best[t - 1] - best[start - 1],
              "followup_observed": stop - t, "gain_over_observed_followup": gain,
              "gain_10": gain if stop - t == FOLLOWUP else None, "category": category,
              "first_record_evaluation": record + 1 if record is not None else None,
              "first_record_lag": record + 1 - t if record is not None else None,
              "first_record_in_10": record is not None and record < t + FOLLOWUP,
              "first_record_location": record_location, "first_record_similarity": record_sim,
              "first_record_smiles": smiles[record] if record is not None else None,
              "first_record_score": scores[record] if record is not None else None}
    rng = np.random.default_rng([RNG_SEED, inv["seed"]])
    assays = []
    for window, first, sims, group in ((PRE, start, pre, pre_majority), (POST, t, post, post_majority)):
        known = [value for value in sims if value is not None]
        result[f"{window}_near_count"] = sum(value >= NEAR for value in known)
        result[f"{window}_comparable_count"] = len(known)
        result[f"{window}_near_fraction"] = (result[f"{window}_near_count"] / len(known) if known else None)
        result[f"{window}_majority"] = group if sims else None
        pairs = []
        for i, sim in enumerate(sims, start=first):
            prior = [fp for fp in fps[:i] if fp is not None]
            archive_sims = (DataStructs.BulkTanimotoSimilarity(fps[i], prior)
                            if fps[i] is not None and prior else [])
            full = 1 - max(archive_sims) if archive_sims else None
            fixed = None
            if len(archive_sims) >= ARCHIVE_SIZE:
                values = np.asarray(archive_sims)
                fixed = 1 - mean(float(values[rng.choice(len(values), ARCHIVE_SIZE, replace=False)].max())
                                 for _ in range(ARCHIVE_DRAWS))
                pairs.append((full, fixed))
            gp = bo[i - n_initial] if i >= n_initial else {}
            assays.append({**identity, "category": category, "window": window,
                           "evaluation": i + 1, "bo_step": i + 1 - n_initial if gp else None,
                           "canonical_smiles": smiles[i], "score": scores[i], "incumbent_similarity": sim,
                           "prior_fingerprint_count": len(prior), "full_archive_distance": full,
                           "fixed_archive_distance": fixed, **{key: gp.get(key) for key in
                           ("mu", "latent_std", "predictive_std", "error", "coverage_50", "coverage_80", "coverage_95")}})
        result[f"{window}_novelty_n"] = len(pairs)
        result[f"{window}_full_novelty"] = mean(pair[0] for pair in pairs) if pairs else None
        result[f"{window}_fixed_novelty"] = mean(pair[1] for pair in pairs) if pairs else None
    return result, assays


def gp_summary(assays):
    table = []
    for key, group in assays.groupby(["task", "policy", "category", "window"], sort=True):
        # Summarize within seed first so a window with missing predictions cannot dominate.
        grouped = group.assign(square=group["error"] ** 2, absolute=group["error"].abs()).groupby("seed")
        squared = grouped["square"].mean().pow(0.5)
        table.append(dict(zip(("task", "policy", "category", "window"), key),
                          assays=len(group), n_seeds=group["seed"].nunique(), n_residuals=group["error"].count(),
                          n_intervals=group["coverage_95"].count(), n_error_seeds=squared.count(),
                          n_interval_seeds=grouped["coverage_95"].count().gt(0).sum(), rmse=squared.mean(),
                          mae=grouped["absolute"].mean().mean(), signed_error=grouped["error"].mean().mean(),
                          mean_predictive_std=grouped["predictive_std"].mean().mean(),
                          **{f"coverage_{level}": grouped[f"coverage_{level}"].mean().mean() for level in (50, 80, 95)}))
    return pd.DataFrame(table)


def fmt(value, digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def command_path(path):
    cwd = Path.cwd()
    return path.relative_to(cwd).as_posix() if path.is_relative_to(cwd) else str(path)


def markdown_report(checkpoints, calibration, source, output):
    lines = ["# AFGG first-stall analysis", "", f"Source snapshot `{source.name}`. "
             f"The tables cover {len(checkpoints)} runs across {checkpoints.task.nunique()} tasks.", "",
             "Evaluation 1 is the first scored initialization molecule. The first eligible "
             "checkpoint is immediately after evaluation 40 (BO step 30 with ten initial molecules). A stall "
             "requires a gain strictly below 0.01 over the last 20 evaluations. Saved observations "
             "measure budget positions. The logs do not resolve physical calls or cache hits.", "",
             "Near means Tanimoto similarity ≥ 0.50 to the fixed checkpoint incumbent, using "
             "binary radius-2 Morgan fingerprints (2,048 bits, chirality off). Incumbent ties use "
             "the earliest evaluation. Near fractions show near/comparable counts and include the incumbent "
             "when it falls in the window. The first record "
             "is the earliest score strictly above the checkpoint best anywhere in the observed tail. "
             "Late records are retained, and a zero ten-assay gain is reported only with ten observed assays.", "",
             "A nearby refinement has a near-majority trailing window and a near first record within ten assays. "
             "A local or remote stall has zero ten-assay gain and a strict near or far majority, respectively, "
             "in both windows. The remaining zero-gain runs show mixed or shifted sampling. These categories use "
             "follow-up observations for description. At the checkpoint only the trailing window is available.", ""]
    gain = checkpoints.get("gain_10", pd.Series(dtype=float))
    if gain.notna().any():
        n_zero, n_gain, n_remote = (gain.eq(0).sum(), gain.gt(0).sum(),
                                    checkpoints.category.eq("Remote stall").sum())
        no_record = checkpoints.first_record_evaluation.isna() & checkpoints.checkpoint_evaluation.notna()
        lines += [f"**{n_zero} of {n_zero + n_gain} stalls with ten observed assays had zero gain.** "
                  f"{n_remote} had far-majority sampling in both windows. "
                  f"{gain.ge(float(STALL_GAIN)).sum()} gained at least 0.01 within ten assays. "
                  f"{no_record.sum()} had no later record in the saved history.", ""]
    for task, group in checkpoints.groupby("task", sort=True):
        lines += [f"## {TITLES.get(task, task)} · AFGG (SeqFlow)", "",
                  "| Seed | Eval (BO step) | Incumbent eval / score | Near before | Near after | First later record | Ten-assay gain | Observed pattern |",
                  "| ---: | ---: | --- | ---: | ---: | --- | ---: | --- |"]
        for r in group.itertuples(index=False):
            if pd.isna(r.checkpoint_evaluation):
                lines.append(f"| {r.seed} | — | — | — | — | — | — | {r.category} |")
                continue
            record = "None in observed tail" if pd.isna(r.first_record_evaluation) else (
                f"{int(r.first_record_evaluation)} (+{int(r.first_record_lag)}), "
                f"{r.first_record_location} ({fmt(r.first_record_similarity, 2)})")
            lines.append(f"| {r.seed} | {int(r.checkpoint_evaluation)} ({int(r.checkpoint_bo_step)}) | "
                         f"{int(r.incumbent_evaluation)} / {fmt(r.incumbent_score, 5)} | "
                         f"{int(r.trailing_20_near_count)}/{int(r.trailing_20_comparable_count)} | "
                         f"{int(r.next_10_near_count)}/{int(r.next_10_comparable_count)} | "
                         f"{record} | {fmt(r.gain_10, 5)} | {r.category} |")
        lines += ["", f"[Incumbent and first-record SMILES, novelty and checkpoint sensitivity](tables/{task}.csv)", ""]

    if gain.notna().any():
        lines += ["## Checkpoint counting sensitivity", "",
                  "The task CSVs include the first stall and ten-assay gain under two alternate starting points.", ""]
        for label, description in (("strictly_after_40", "Starting at evaluation 41"),
                                   ("40_bo_steps", "Starting after 40 BO steps (excluding initialization from the count)")):
            alternative = checkpoints[f"gain_10_at_{label}"]
            paired = gain.notna() & alternative.notna()
            changed = (checkpoints.checkpoint_evaluation != checkpoints[f"checkpoint_at_{label}"])
            zero = alternative[paired].eq(0).sum()
            lines.append(f"- {description} moved {(changed & paired).sum()} of {paired.sum()} comparable checkpoints, "
                         f"with {zero} zero-gain windows.")
        lines.append("")
    lines += ["## Fixed-size novelty check", "",
              "Novelty is one minus the largest Tanimoto similarity to an earlier observation. "
              "For each molecule, the fixed-size calculation averages this distance over 100 uniform draws "
              "of 20 fingerprintable earlier observations without replacement within each draw. Both "
              "versions include eligible initialization molecules and use the same query points when compared. "
              "The random seed is fixed. The following are equal-seed mean distances before → after.", ""]
    for task, group in checkpoints.groupby("task", sort=True):
        cols = [f"{window}_{archive}_novelty" for archive in ("full", "fixed") for window in (PRE, POST)]
        paired = group.dropna(subset=cols) if set(cols) <= set(group.columns) else group.iloc[:0]
        if not paired.empty:
            full_before, full_after, fixed_before, fixed_after = (fmt(paired[c].mean()) for c in cols)
            lines.append(f"- {TITLES.get(task, task)} — full {full_before} → {full_after}, "
                         f"fixed size {fixed_before} → {fixed_after} ({len(paired)} seeds).")
    lines += ["", "## Chosen-point GP calibration", "",
              "Residuals are observed score minus the saved pre-evaluation mean. Central 50%, 80% and 95% "
              "Gaussian interval coverage uses the saved observation-predictive standard deviation. "
              "RMSE and coverage are calculated within seed and averaged across the represented seeds. "
              "Missing joins or uncertainties reduce the reported denominators. A prediction describes the "
              "selected molecule before its assay. Its residual is only available after the assay.", ""]
    for task, group in calibration[calibration.window == POST].groupby("task", sort=True) if len(calibration) else ():
        entries = [f"{r.category.lower()} {fmt(r.rmse)} RMSE, "
                   f"{fmt(100 * r.coverage_95, 1) + '%' if r.n_intervals else '—'} coverage "
                   f"({r.n_residuals} residuals, {r.n_intervals} intervals across "
                   f"{r.n_seeds} {'seed' if r.n_seeds == 1 else 'seeds'})" for r in group.itertuples(index=False)]
        lines.append(f"- {TITLES.get(task, task)} — " + " / ".join(entries) + ".")
    lines += ["", "[Calibration by task, pattern and window](gp_calibration.csv) · "
              "[Assay-level joins and novelty](assays.csv) · [Source hashes and settings](diagnostics.json)", "",
              "## What the logs can answer", "",
              "The ten-assay gains describe the recorded AFGG policy. Fingerprint proximity classifies "
              "molecules relative to the incumbent. A held-out estimate of Δ₁₀ and its upper uncertainty bound "
              "require matched starting checkpoints with candidates in two prespecified series, observed labels "
              "along each branch, and the same continuation policy in both branches. The 0.01 hypothesis for "
              "equally weighted DRD2 and scaffold hopping "
              "remains open.", "",
              "## Reproduce", "", "```powershell",
              "conda run -n hdbo_benchmark python -m hdbo_benchmark.evaluation.stall_analysis "
              f'--input-root "{command_path(source)}" --output-root "{command_path(output)}"', "```", ""]
    return "\n".join(lines)


def analyze(source, output):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Output and checkpoint roots must be disjoint")
    paths = sorted(io_path(source).glob(f"{POLICY}_*_status.json"))
    if not paths:
        raise ValueError("No AFGG run statuses in the supplied snapshot directory")
    identities, snapshots = set(), []
    for path in paths:
        run = load_run(path, PLANNED_BO, solver=POLICY)
        inv = run["inventory"]
        key = (inv["task"], inv["seed"])
        if key in identities:
            raise ValueError(f"Duplicate task/seed in snapshot: {key}")
        identities.add(key)
        snapshots.append(run)
    rows, assays = [], []
    for run in snapshots:
        row, window_rows = summarize_run(run)
        rows.append(row)
        assays.extend(window_rows)
    checkpoints, points = pd.DataFrame(rows), pd.DataFrame(assays)
    for column in ("checkpoint_evaluation", "checkpoint_bo_step", "incumbent_evaluation", "first_record_evaluation",
                   "first_record_lag", "checkpoint_at_strictly_after_40", "checkpoint_at_40_bo_steps"):
        if column in checkpoints:
            checkpoints[column] = checkpoints[column].astype("Int64")
    calibration = gp_summary(points) if len(points) else pd.DataFrame()
    sources = [entry for run in snapshots for entry in run["sources"]]
    if any(digest_file(Path(entry["path"])) != entry["sha256"] for entry in sources):
        raise RuntimeError("Raw checkpoint files changed while the analysis was running")
    io_path(output / "tables").mkdir(parents=True, exist_ok=True)
    for task, group in checkpoints.groupby("task", sort=True):
        group.sort_values("seed").to_csv(io_path(output / "tables" / f"{task}.csv"), index=False)
    points.to_csv(io_path(output / "assays.csv"), index=False)
    calibration.to_csv(io_path(output / "gp_calibration.csv"), index=False)
    write_json(output / "diagnostics.json", {"source": display_path(source), "sources": sources,
               "warnings": {display_path(Path(r["inventory"]["status_file"])): r["warnings"] for r in snapshots if r["warnings"]},
               "fingerprint": FINGERPRINT, "near_threshold": NEAR, "stall_gain": float(STALL_GAIN),
               "minimum_evaluations": MIN_ASSAYS, "lookback": LOOKBACK, "followup": FOLLOWUP,
               "archive_sample_size": ARCHIVE_SIZE, "draws_per_point": ARCHIVE_DRAWS, "rng_seed": RNG_SEED,
               "planned_bo_steps": PLANNED_BO, "source_files_unchanged": True})
    report = markdown_report(checkpoints.sort_values(["task", "seed"]), calibration, source, output)
    io_path(output / "report.md").write_text(report, encoding="utf-8")
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    runs = analyze(args.input_root, args.output_root)
    print(f"Analyzed {len(runs)} runs from {runs.task.nunique()} tasks. See {args.output_root / 'report.md'}.")


if __name__ == "__main__":
    main()
