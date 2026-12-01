"""Compare saved COWBOYS and sequential AFGG runs without invoking either solver."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import cowboys_analysis as analysis
from .cowboys_artifacts import MOLECULAR_SOLVERS
from .cowboys_explainer import evaluated_scores, plain_metrics
from .export_runs import build_run
from .metric_io import digest_file, display_path, io_path, read_json, write_json
from .molecular_metrics import normalized_auc


METHODS = tuple(MOLECULAR_SOLVERS.values())
FULL = "matched_complete_seed_ids"
PREFIX = "common_prefix_all_shared_seed_ids"
OBSERVED = "all_observed_individual"
MOLECULAR_FIELDS = (
    "top_1", "top_10", "top_100", "cumulative_observed_evaluations", "n_unique_valid_molecules", "duplicate_observation_rate",
    "top_10_internal_diversity", "unique_hits", "online_diverse_hits", "distinct_hit_scaffolds",
    "unique_hits_per_observation",
)
KEY = ["method", "task", "seed"]


def load_selected(roots, tasks, planned_steps):
    inventory, runs, diagnostics = [], [], []
    seen = set()
    for solver, root in roots.items():
        if not io_path(root).is_dir():
            raise ValueError(f"Results directory does not exist: {root}")
        method = MOLECULAR_SOLVERS[solver]
        for path in sorted(io_path(root).glob(f"{solver}_*_status.json")):
            status = read_json(path)
            task, seed = status["function_name"], status["seed"]
            identity = (method, task, seed)
            if identity in seen:
                raise ValueError(f"Multiple attempts for {identity}; select a single snapshot")
            seen.add(identity)
            if task not in tasks:
                inventory.append({"method": method, "task": task, "seed": seed,
                                  "status": status["status"], "completed_steps": status["completed_iterations"],
                                  "status_file": display_path(path), "comparison_task": False})
                continue
            run = analysis.load_run(path, planned_steps, solver=solver)
            inv = run["inventory"]
            inv.update(method=method, comparison_task=True, status_file=display_path(path))
            inventory.append(inv)
            diagnostics.append({"method": method, "task": task, "seed": seed,
                                "warnings": run["warnings"], "errors": run["errors"]})
            if not inv["supported"] or not run["rows"]:
                continue
            runs.append(run)
    return runs, pd.DataFrame(inventory), diagnostics


def seed_cohorts(runs, tasks, planned_steps):
    cohorts = {}
    for task in tasks:
        by_method = {method: {r["inventory"]["seed"]: r["inventory"]["completed_steps"]
                             for r in runs if r["inventory"]["task"] == task
                             and r["inventory"]["method"] == method} for method in METHODS}
        shared = sorted(set.intersection(*(set(group) for group in by_method.values())))
        if not shared:
            raise ValueError(f"No shared seed IDs for {task}")
        complete = set.intersection(*({r["inventory"]["seed"] for r in runs
                                        if r["inventory"]["task"] == task
                                        and r["inventory"]["method"] == method
                                        and not r["inventory"]["incomplete"]} for method in METHODS))
        if not complete:
            raise ValueError(f"No shared complete seed IDs for {task}")
        limit = min(group[seed] for group in by_method.values() for seed in shared)
        cohorts[task] = {FULL: {"seeds": sorted(complete), "horizon": planned_steps},
                         PREFIX: {"seeds": shared, "horizon": limit}}
    return cohorts


def initialization_alignment(runs):
    designs = {}
    for run in runs:
        inv = run["inventory"]
        group = designs.setdefault((inv["task"], inv["seed"]), {})
        group[inv["method"]] = [key for key, _, _, _ in run["initial"]]
    rows = []
    for (task, seed), pair in sorted(designs.items()):
        if not all(method in pair for method in METHODS):
            continue
        left, right = (pair[method] for method in METHODS)
        shared = sum((Counter(filter(None, left)) & Counter(filter(None, right))).values())
        comparable = bool(left and right and all(left) and all(right))
        rows.append({"task": task, "seed": seed, "cowboys_initial_count": len(left),
                     "afgg_initial_count": len(right), "shared_molecules": shared if comparable else None,
                     "same_ordered_molecules": left == right if comparable else None})
    return pd.DataFrame(rows)


def prepare_run(run, threshold, cohorts, planned_steps):
    inv = run["inventory"]
    identity = {key: inv[key] for key in KEY}
    analysis.add_chemistry(run, threshold)
    frame = analysis.rolling_frame(pd.DataFrame(run["rows"]).assign(**identity))

    # Use the shared molecular exporter for the additive Top-K, duplicates, scaffolds and hit metrics.
    config = {"hit_threshold": threshold["tau"], "delta": threshold["delta"]}
    exported = build_run(Path(inv["status_file"]), task_config=config, planned_bo_steps=planned_steps)
    budget_rows = []
    for p in exported["trajectory"]:
        hit = p["diversity_by_profile"]["primary"]
        budget_rows.append({"iteration": p["bo_step"], **identity,
                            **{key: p["quality"][key] for key in ("top_1", "top_10", "top_100")},
                            **{key: p[key] for key in ("cumulative_observed_evaluations", "n_unique_valid_molecules", "duplicate_observation_rate",
                                                     "top_10_internal_diversity")},
                            **{key: hit[key] for key in ("unique_hits", "online_diverse_hits", "distinct_hit_scaffolds",
                                                         "unique_hits_per_observation")}})
    budget = pd.DataFrame(budget_rows, columns=["iteration", *KEY, *MOLECULAR_FIELDS])
    frame = frame.merge(budget, on=["iteration", *KEY], how="left", validate="one_to_one")
    frame["incomplete"] = inv["incomplete"]
    frame["matched_complete"] = inv["seed"] in cohorts[FULL]["seeds"] and not inv["incomplete"]
    horizons = {OBSERVED: len(frame)}
    for cohort, details in cohorts.items():
        if inv["seed"] in details["seeds"] and len(frame) >= details["horizon"]:
            horizons[cohort] = details["horizon"]
    summaries = []
    for cohort, limit in horizons.items():
        steps = frame.loc[frame.iteration <= limit]
        trajectory = [p for p in exported["trajectory"] if p["bo_step"] <= limit]
        summary = analysis.summarize_run(steps, inv, limit)
        summary.update(**identity, cohort=cohort, initial_best=steps.initial_best.iloc[0],
                       score_gain_from_initial=summary["final_best"] - steps.initial_best.iloc[0],
                       observed_bo_steps=inv["completed_steps"])
        summary.update({f"final_{key}": steps[key].iloc[-1] for key in MOLECULAR_FIELDS})
        summary.update({f"trapezoid_auc_{key}": normalized_auc(trajectory, lambda p: p["quality"][key])[0]
                        for key in ("top_1", "top_10", "top_100")})
        summaries.append(summary)
    return frame, budget, summaries


def side_by_side(summary):
    stats = summary.select_dtypes(include="number").columns.difference(["seed"])
    rows = []
    for (task, cohort), group in summary.groupby(["task", "cohort"], sort=False):
        names = {method: group.loc[group.method == method, stats] for method in METHODS}
        for metric in stats:
            left, right = (names[method][metric].dropna() for method in METHODS)
            rows.append({"task": task, "cohort": cohort, "metric": metric,
                         "cowboys_mean": left.mean(), "cowboys_sd": left.std(ddof=1), "cowboys_n": len(left),
                         "afgg_mean": right.mean(), "afgg_sd": right.std(ddof=1), "afgg_n": len(right),
                         "afgg_minus_cowboys": right.mean() - left.mean() if cohort != OBSERVED else np.nan})
    return pd.DataFrame(rows)


def make_tables(data, inventory, summaries, comparison, bins, output):
    analysis.save_table(inventory.drop(columns="configuration"), output, "00_run_inventory")
    sections = {
        "01_optimization_summary": ("initial_best", "final_best", "best_so_far_auc", "score_gain_from_initial",
                                    "final_top_1", "final_top_10", "final_top_100", "trapezoid_auc_",
                                    "strict_improvements", "improvement_frequency", "last_improving", "longest_no"),
        "02_diversity_summary": ("nn_distance", "duplicate", "generator", "top10", "top_10_internal",
                                 "circles", "quality", "scaffold", "unique_", "diverse_hits", "tau"),
        "03_gp_summary": ("gp_", "coverage", "mean_z", "nll", "sharpness", "predictive_std"),
        "04_acquisition_summary": ("ei", "gain", "success", "frequency", "pi", "brier", "epsilon"),
    }
    for name, fragments in sections.items():
        mask = comparison.metric.map(lambda metric: any(fragment in metric for fragment in fragments))
        analysis.save_table(comparison.loc[mask & (comparison.cohort != OBSERVED)], output, name)
    analysis.save_table(bins, output, "05_gp_novelty_bins")
    analysis.save_table(comparison, output, "06_all_metrics_side_by_side")
    analysis.write_csv(data, output / "per_iteration_metrics.csv")
    analysis.write_csv(inventory, output / "run_inventory.csv")
    analysis.write_csv(summaries, output / "per_seed_summary.csv")
    analysis.write_csv(analysis.aggregate_seeds(summaries, ("task", "method", "cohort")),
                       output / "per_task_summary.csv")
    analysis.write_csv(analysis.aggregate_seeds(summaries, ("task", "method", "cohort", "max_sampling_steps")),
                       output / "configuration_summary.csv")


def write_report(output, tasks, inventory, cohorts, thresholds, comparison, plots, diagnostics):
    lines = ["# COWBOYS and AFGG (SeqFlow)", "",
             "All metrics come from saved observations and pre-evaluation predictions. "
             "The comparison uses the selected tasks with a shared complete budget cohort.", ""]
    starts = diagnostics["initialization_alignment"]
    if starts["audited_pairs"]:
        lines += [f"**Starting designs.** {starts['identical_pairs']} of {starts['audited_pairs']} audited task and seed pairs "
                  "have identical starting molecules in the same order. The curves describe the methods with their recorded initializations. "
                  "[Starting-molecule audit](tables/07_initialization_alignment.csv)", ""]
    extra = inventory.loc[(inventory.method == METHODS[1]) & ~inventory.comparison_task]
    if not extra.empty:
        descriptions = ", ".join(f"{analysis.TITLES.get(task, task)} ({count} runs)"
                                 for task, count in extra.groupby("task").size().items())
        lines += [f"The inventory also includes {descriptions} from the AFGG snapshot.", ""]
    lines += ["## Results by task", ""]
    for task in tasks:
        details = cohorts[task]
        inv = inventory.loc[inventory.comparison_task & (inventory.task == task)]
        n = len(details[FULL]["seeds"])
        lines.extend([f"### {analysis.TITLES.get(task, task)}", "",
                      f"The full-budget comparison uses {n} shared seed IDs "
                      f"({', '.join(map(str, details[FULL]['seeds']))}) at {details[FULL]['horizon']} BO steps. "
                      f"The fixed quality cutoff is {thresholds[task]['tau']:.4f}.", ""])
        keys = {"initial_best": "Initial best", "final_best": "Endpoint best", "best_so_far_auc": "Best-score AUC",
                "final_top_10": "Mean top-10 score", "final_top10_pairwise_distance": "Top-10 molecular distance",
                "final_circles": "Diverse high-quality hits", "gp_rmse": "Online GP RMSE",
                "coverage_95": "GP 95% coverage", "improvement_frequency": "Strict improvement rate",
                "pi_brier": "Improvement probability Brier score"}
        view = comparison.loc[(comparison.task == task) & (comparison.cohort == FULL)].set_index("metric")
        def display(mean, sd, count):
            if not count:
                return "missing"
            return f"{mean:.4f} ± {sd:.4f} ({count})" if count > 1 else f"{mean:.4f} (1)"
        rows = [{"Metric": title,
                 "COWBOYS": display(r.cowboys_mean, r.cowboys_sd, r.cowboys_n),
                 "AFGG": display(r.afgg_mean, r.afgg_sd, r.afgg_n)}
                for key, title in keys.items() for r in [view.loc[key]]]
        lines += [analysis.markdown_table(pd.DataFrame(rows)), ""]
        best, auc = view.loc["final_best"], view.loc["best_so_far_auc"]
        direction = lambda value: "higher" if value > 0 else "lower" if value < 0 else "the same"
        lines += [f"AFGG's mean endpoint was {direction(best.afgg_minus_cowboys)} "
                  f"({best.afgg_minus_cowboys:+.4f} AFGG minus COWBOYS). The mean AUC difference was "
                  f"{auc.afgg_minus_cowboys:+.4f} score units.", ""]
        if details[PREFIX] != details[FULL]:
            prefix = comparison.loc[(comparison.task == task) & (comparison.cohort == PREFIX)
                                    & (comparison.metric == "final_best")].iloc[0]
            lines += [f"At the common {details[PREFIX]['horizon']}-step horizon across "
                      f"all {len(details[PREFIX]['seeds'])} shared seed IDs, endpoint means were "
                      f"{prefix.cowboys_mean:.4f} for COWBOYS and {prefix.afgg_mean:.4f} for AFGG.", ""]
        partial = inv.loc[inv.supported.eq(True) & inv.incomplete.eq(True)]
        if not partial.empty:
            ends = ", ".join(f"seed {r.seed} at step {int(r.completed_steps)}" for r in partial.itertuples())
            lines += [f"The partial COWBOYS traces end at {ends}.", ""]
        caps = inv.loc[inv.method == METHODS[0], "max_sampling_steps"].dropna().astype(int).value_counts()
        if len(caps) > 1:
            lines += ["COWBOYS uses mixed sampling caps in this task (" + ", ".join(
                f"{cap:,} steps for {count} run{'s' if count > 1 else ''}" for cap, count in sorted(caps.items()))
                + "). The configuration table retains the cap for each group.", ""]
    lines += ["## Reading the comparison", "",
              "Seed IDs align the budget cohorts. AFGG used GuacaMol starts and SeqFlow, and COWBOYS used its archived starts and ZINC VAE. "
              "The score differences describe those full pipelines. The archived COWBOYS status files lack per-run oracle versions.", "",
              "Thick curves use the shared complete seed IDs. Faint traces show all available seeds, with dotted traces for incomplete runs. "
              "Shading is one sample SD across seed estimates. Rolling diagnostics use 25 BO steps with at least 10 valid observations per seed. "
              "Mean best-score AUC averages BO steps 1 through the stated horizon. Top-K trapezoidal AUC also includes initialization.", "",
              "Each task uses the archived COWBOYS 90th-percentile score across its saved evaluations as the common retrospective hit cutoff. "
              "The #Circles proxy uses the original greedy distance ≥ 0.4 rule. The separate offline diverse-hit count uses a strict > 0.4 rule.", "",
              "AFGG logs final guided-pool diversity. COWBOYS logs accepted pCN decodings. The candidate plots show the counts with those distinct sampler semantics. "
              "GP metrics measure predictions on the molecules each policy selected. Actual oracle-call counts and unselected molecule scores are unavailable.", "",
              "## Figures", ""]
    lines += [f"- [{plot['title']}]({plot['png']}) · [PDF]({plot['pdf']})" for plot in plots]
    lines += ["", "## Data and validation", "",
              "- [All metrics side by side](tables/06_all_metrics_side_by_side.html) · [CSV](tables/06_all_metrics_side_by_side.csv)",
              "- [Per-seed summaries](per_seed_summary.csv) · [Per-iteration data](per_iteration_metrics.csv) · [Initialization and Top-K trajectories](molecular_trajectories.csv)",
              "- [Run inventory](tables/00_run_inventory.html) · [Sampling-cap breakdown](configuration_summary.csv) · [Plot counts](tables/plot_counts.csv)",
              f"- [Validation and source hashes](diagnostics.json) ({diagnostics['validation_errors']} recorded validation errors)", ""]
    if diagnostics["invalid_selected_records"]:
        lines += [f"{diagnostics['invalid_selected_records']} BO records have an empty or invalid molecular identity. "
                  "Their raw scores remain in the per-iteration data. Molecular and selected-point GP metrics omit those records.", ""]
    io_path(output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def compare(cowboys_root, afgg_root, output, tasks, planned_steps=300):
    roots = {"cowboys": Path(cowboys_root).resolve(), "afgg_seqflow": Path(afgg_root).resolve()}
    output = Path(output).resolve()
    if any(output == root or root in output.parents or output in root.parents for root in roots.values()):
        raise ValueError("Report output and raw-results roots must be disjoint")
    if planned_steps < 1:
        raise ValueError("Planned BO steps must be positive")
    runs, inventory, issues = load_selected(roots, tasks, planned_steps)
    cohorts = seed_cohorts(runs, tasks, planned_steps)
    alignment = initialization_alignment(runs)
    analysis.save_table(alignment, output, "07_initialization_alignment")
    thresholds = analysis.thresholds_for([r for r in runs if r["inventory"]["method"] == METHODS[0]])
    frames, budgets, summaries, scores, plain = [], [], [], [], []
    for run in runs:
        task = run["inventory"]["task"]
        frame, budget, rows = prepare_run(run, thresholds[task], cohorts[task], planned_steps)
        frames.append(frame)
        budgets.append(budget)
        summaries.extend(rows)
        if frame.matched_complete.iloc[0]:
            method = run["inventory"]["method"]
            scores.append(evaluated_scores(frame, [run]).assign(method=method))
            plain.append(plain_metrics(frame)[0].assign(method=method))
    data = pd.concat(frames, ignore_index=True)
    summaries = pd.DataFrame(summaries)
    bins = pd.concat([analysis.novelty_bins(group).assign(method=method)
                      for method, group in data.loc[data.matched_complete].groupby("method")], ignore_index=True)
    comparison = side_by_side(summaries)
    make_tables(data, inventory, summaries, comparison, bins, output)
    analysis.write_csv(pd.concat(budgets, ignore_index=True), output / "molecular_trajectories.csv")

    from .method_comparison_plots import make_plots

    plots = make_plots(data, bins, summaries, pd.concat(scores, ignore_index=True),
                       pd.concat(plain, ignore_index=True), output, tasks, cohorts, planned_steps, full_cohort=FULL)
    sources = {item["path"]: item["sha256"] for run in runs for item in run["sources"]}
    changed = [path for path, digest in sources.items() if digest_file(Path(path)) != digest]
    diagnostics = {"planned_steps": planned_steps, "task_order": tasks, "cohorts": cohorts,
                   "thresholds": thresholds, "fingerprint": analysis.FINGERPRINT, "runs": issues,
                   "validation_errors": sum(len(issue["errors"]) for issue in issues),
                   "invalid_selected_records": int((~data.valid_smiles).sum()),
                   "initialization_alignment": {"audited_pairs": int(alignment.same_ordered_molecules.notna().sum()),
                                                "identical_pairs": int(alignment.same_ordered_molecules.eq(True).sum())},
                   "sources_unchanged": not changed, "source_sha256": sources, "changed_sources": changed,
                   "figures": plots}
    write_json(output / "diagnostics.json", diagnostics)
    write_report(output, tasks, inventory, cohorts, thresholds, comparison, plots, diagnostics)
    if changed:
        raise RuntimeError("Source checkpoint hashes changed during analysis")
    return diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cowboys-root", type=Path, required=True)
    parser.add_argument("--afgg-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task", action="append", required=True, help="Task key in display order. Repeat for each task.")
    parser.add_argument("--planned-steps", type=int, default=300)
    args = parser.parse_args(argv)
    diagnostics = compare(args.cowboys_root, args.afgg_root, args.output_root, tuple(dict.fromkeys(args.task)), args.planned_steps)
    print(f"Wrote {len(diagnostics['figures'])} figures and {args.output_root / 'report.md'}")
    print(f"Validation errors: {diagnostics['validation_errors']}; sources unchanged: {diagnostics['sources_unchanged']}")


if __name__ == "__main__":
    main()
