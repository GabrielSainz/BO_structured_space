"""Task-faceted figures for the archived COWBOYS and AFGG comparison."""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import cowboys_analysis as analysis
from .cowboys_artifacts import MOLECULAR_SOLVERS
from .cowboys_explainer import STAGES
from .metric_io import io_path


METHODS = tuple(MOLECULAR_SOLVERS.values())
COLORS = dict(zip(METHODS, ("#237092", "#b44b25")))
STYLES = ("-", "--")


def make_plots(data, bins, summaries, scores, plain, output, tasks, cohorts, planned_steps, *, full_cohort):
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.titleweight": "semibold", "grid.alpha": .2, "savefig.dpi": 180})
    manifest, counts = [], []
    matched = data.loc[data.matched_complete]

    def task_grid():
        columns = min(3, len(tasks))
        rows = math.ceil(len(tasks) / columns)
        fig, grid = plt.subplots(rows, columns, squeeze=False, figsize=(5.8 * columns, 4.65 * rows))
        axes = list(grid.flat)
        for ax, task in zip(axes, tasks):
            ax.set_title(f"{analysis.TITLES.get(task, task)}\n{len(cohorts[task][full_cohort]['seeds'])} complete shared seed IDs")
            ax.grid(axis="y", linewidth=.7)
            ax.set_axisbelow(True)
        for ax in axes[len(tasks):]:
            ax.set_visible(False)
        return fig, axes

    def save(fig, name, title, caption, section="core"):
        relative = f"figures/{section}/{name}"
        io_path(output / relative).parent.mkdir(parents=True, exist_ok=True)
        legend = {}
        for ax in fig.axes:
            handles, labels = ax.get_legend_handles_labels()
            for label, handle in zip(labels, handles):
                legend.setdefault(label, handle)
        if legend:
            fig.legend(legend.values(), legend.keys(), loc="lower center", bbox_to_anchor=(.5, .012),
                       ncol=min(3, len(legend)) if len(legend) < 4 else 2, fontsize=8.5, frameon=False)
        height = fig.get_figheight()
        fig.suptitle(title, x=.06, ha="left", y=1 - .07 / height, fontsize=15, fontweight="semibold")
        fig.text(.06, 1 - .37 / height, caption, va="top", color="#48525a", fontsize=9)
        bottom = (.60 if len(legend) >= 4 else .43) / height if legend else .02
        fig.tight_layout(rect=(0, bottom, 1, 1 - .70 / height))
        for extension in ("png", "pdf"):
            fig.savefig(io_path(output / f"{relative}.{extension}"))
        plt.close(fig)
        manifest.append({"title": title, "png": relative + ".png", "pdf": relative + ".pdf"})

    for name, title, series, ylabel, limits in analysis.CORE:
        if name.startswith("04_"):
            title = "Candidate generator variety"
            ylabel = "Distinct decoded molecules"
            series = [(series[0][0], "Within this step"), (series[1][0], "New to sampling history")]
        elif name.startswith("05_"):
            ylabel = "Saved distinct candidates (max 10)"
            series = [(series[0][0], "Saved distinct candidates")]
        fig, axes = task_grid()
        for ax, task in zip(axes, tasks):
            group = data.loc[data.task == task]
            for method in METHODS:
                method_data = group.loc[group.method == method]
                color = COLORS[method]
                for idx, (key, label) in enumerate(series):
                    for _, seed in method_data.groupby("seed"):
                        y = seed[key].to_numpy(dtype=float)
                        x = seed.iteration.to_numpy()
                        if key == "current_best" and np.isfinite(seed.initial_best.iloc[0]):
                            x, y = np.r_[0, x], np.r_[seed.initial_best.iloc[0], y]
                        incomplete = seed.incomplete.iloc[0]
                        ax.plot(x, y, color=color, alpha=.19, lw=.9, ls=":" if incomplete else STYLES[idx])
                        if incomplete and np.isfinite(y[-1]):
                            ax.scatter(x[-1], y[-1], marker="x", color=color, s=22, alpha=.65)
                    complete = method_data.loc[method_data.matched_complete]
                    stat = analysis.curve_statistics(complete, key)
                    if key == "current_best":
                        start = complete.groupby("seed").initial_best.first().dropna()
                        stat.loc[0] = [start.mean(), start.std(ddof=1), len(start)]
                        stat = stat.sort_index()
                    for step, row in stat.iterrows():
                        counts.append({"figure": name, "task": task, "method": method, "series": key,
                                       "iteration": step, "n_seeds": int(row["n"]), "mean": row["mean"], "sd": row.sd})
                    x = stat.index.to_numpy()
                    mean, sd = stat["mean"].to_numpy(), stat.sd.to_numpy()
                    line_label = method if len(series) == 1 else f"{method} · {label}"
                    ax.plot(x, mean, color=color, lw=2, ls=STYLES[idx], label=line_label)
                    lower = mean - sd if key == "current_best" else np.maximum(0, mean - sd)
                    upper = mean + sd if limits is None else np.minimum(limits[1], mean + sd)
                    ax.fill_between(x, lower, upper, color=color, alpha=.13)
            if name.startswith("10_"):
                ax.axhline(.95, color="#667078", lw=1, ls=":", label="Nominal 0.95")
            ax.set(xlim=(0, planned_steps), xlabel="BO step", ylabel=ylabel)
            if limits:
                ax.set_ylim(*limits)
            elif name.startswith("01_") and task in {"albuterol_similarity", "drd2_docking"}:
                ax.set_ylim(0, 1.02)
        caption = "Thick lines are complete-cohort means ± 1 sample SD. Faint dotted traces end at the last saved step."
        if name.startswith("04_"):
            caption = "COWBOYS counts accepted pCN decodings. AFGG counts unique molecules in its final guided pool."
        save(fig, name, title, caption)

    fig, axes = task_grid()
    for ax, task in zip(axes, tasks):
        group = matched.loc[matched.task == task].dropna(subset=["mu", "y"])
        if not group.empty:
            lo, hi = min(group.mu.min(), group.y.min()), max(group.mu.max(), group.y.max())
            ax.plot([lo, hi], [lo, hi], lw=1, color="#626a70", ls=":", label="Perfect prediction")
        notes = []
        for method in METHODS:
            points = group.loc[group.method == method]
            rmse = summaries.loc[(summaries.task == task) & (summaries.method == method)
                                 & (summaries.cohort == full_cohort), "gp_rmse"].dropna()
            ax.scatter(points.mu, points.y, s=11, color=COLORS[method], alpha=.22, label=method, linewidths=0)
            notes.append(f"{method}  RMSE {rmse.mean():.3f}  ·  {len(points):,} points")
            counts.append({"figure": "08_predicted_vs_observed", "task": task, "method": method,
                           "series": "scatter", "n_records": len(points), "n_seeds": len(rmse),
                           "mean": rmse.mean(), "sd": rmse.std(ddof=1)})
        ax.text(.02, .98, "\n".join(notes), transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 3})
        ax.set(xlabel="Pre-evaluation GP mean", ylabel="Observed score")
    save(fig, "08_predicted_vs_observed", "Online GP predictions versus observed scores",
         "Each point is a selected molecule. The annotated RMSE averages the seed-level RMSE values.")

    fig, axes = task_grid()
    x = np.arange(len(analysis.BIN_LABELS))
    for ax, task in zip(axes, tasks):
        for idx, method in enumerate(METHODS):
            group = bins.loc[(bins.task == task) & (bins.method == method) & (bins.row_type == "task")]
            group = group.set_index("bin").reindex(analysis.BIN_LABELS)
            positions = x + (idx - .5) * .32
            mean, sd = group.rmse_mean.to_numpy(), group.rmse_sd.to_numpy()
            ax.bar(positions, mean, .29, color=COLORS[method], alpha=.8, label=method)
            finite = np.isfinite(sd) & np.isfinite(mean)
            if finite.any():
                ax.errorbar(positions[finite], mean[finite], yerr=[np.minimum(mean[finite], sd[finite]), sd[finite]],
                            fmt="none", ecolor=COLORS[method], capsize=3)
            for pos, (_, row) in zip(positions, group.iterrows()):
                counts.append({"figure": "11_gp_error_by_novelty", "task": task, "method": method,
                               "series": row.name, "n_records": int(row.n_valid), "n_seeds": int(row.n_seeds),
                               "mean": row.rmse_mean, "sd": row.rmse_sd})
                ax.text(pos, .025, f"{int(row.n_seeds)}s", fontsize=7, ha="center", transform=ax.get_xaxis_transform())
        ax.set(xticks=x, xticklabels=analysis.BIN_LABELS, xlabel="Logged nearest-previous distance",
               ylabel="Online GP RMSE", ylim=(0, None))
    save(fig, "11_gp_error_by_novelty", "GP error by selected-molecule novelty",
         "Mean ± sample SD across seed RMSEs. A seed needs at least five residuals in a bin. s denotes seed count.")

    score_edges = {task: np.histogram_bin_edges(scores.loc[scores.task == task, "y"].dropna(), bins=25)
                   for task in tasks}
    histogram_rows = []
    fig, axes = task_grid()
    for ax, task in zip(axes, tasks):
        edges = score_edges[task]
        for method in METHODS:
            group = scores.loc[(scores.task == task) & (scores.method == method)]
            totals = np.zeros(len(edges) - 1, dtype=int)
            for (seed, phase), phase_rows in group.groupby(["seed", "phase"]):
                y = phase_rows.y.dropna()
                hist = np.histogram(y, bins=edges)[0]
                totals += hist
                histogram_rows.extend(_histogram_rows(task, method, seed, phase, y, hist, edges))
            ax.stairs(totals, edges, label=method, color=COLORS[method], lw=1.8)
        ax.set(xlabel="Observed score", ylabel="Evaluation count")
    save(fig, "01_all_evaluated_scores_histogram", "Distribution of all evaluated scores",
         "Complete-cohort evaluations, including the ten initial molecules per run. Both methods share task-specific bin edges.",
         "explainer")

    fig, axes = plt.subplots(len(tasks), len(STAGES), squeeze=False, figsize=(14, 3.2 * len(tasks)), sharey="row")
    for axes_row, task in zip(axes, tasks):
        edges = score_edges[task]
        for ax, (stage, start, end, label) in zip(axes_row, STAGES):
            ax.set_title(f"{analysis.TITLES.get(task, task)}\n{label}", fontsize=9)
            for method in METHODS:
                group = matched.loc[(matched.task == task) & (matched.method == method)
                                    & matched.iteration.between(start, end)]
                seed_histograms = []
                for seed, seed_rows in group.groupby("seed"):
                    y = seed_rows.y.dropna()
                    hist = np.histogram(y, bins=edges)[0]
                    histogram_rows.extend(_histogram_rows(task, method, seed, stage, y, hist, edges))
                    if len(y):
                        seed_histograms.append(100 * hist / len(y))
                if seed_histograms:
                    ax.stairs(np.mean(seed_histograms, axis=0), edges, label=method, color=COLORS[method], lw=1.6)
            ax.set(xlabel="Observed score", ylabel="Mean % per bin")
    save(fig, "02_score_distribution_by_stage", "Early, middle and late score distributions",
         "Each stage averages per-seed percentages over the complete cohort. Bins match the all-evaluation histogram.",
         "explainer")
    analysis.write_csv(pd.DataFrame(histogram_rows), output / "tables" / "score_histogram_counts.csv")

    fig, axes = task_grid()
    labels = ["Early\nobserved", "Late\nobserved", "Late\npredicted"]
    x = np.arange(len(labels))
    for ax, task in zip(axes, tasks):
        for idx, method in enumerate(METHODS):
            group = plain.loc[(plain.task == task) & (plain.method == method)]
            columns = [group.loc[group.period == period, key].dropna() for period, key in
                       (("first100", "record_wins_per100"), ("last100", "record_wins_per100"),
                        ("last100", "predicted_wins_per100"))]
            mean = np.array([values.mean() for values in columns])
            sd = np.array([values.std(ddof=1) for values in columns])
            positions = x + (idx - .5) * .34
            ax.bar(positions, mean, .31, color=COLORS[method], alpha=.83, label=method)
            finite = np.isfinite(mean) & np.isfinite(sd)
            if finite.any():
                ax.errorbar(positions[finite], mean[finite], yerr=[np.minimum(mean[finite], sd[finite]), sd[finite]],
                            fmt="none", ecolor=COLORS[method], capsize=3)
            for label, values in zip(labels, columns):
                counts.append({"figure": "03_record_wins_per_100_evaluations", "task": task, "method": method,
                               "series": label.replace("\n", " "), "n_seeds": len(values),
                               "mean": values.mean(), "sd": values.std(ddof=1)})
        ax.set(xticks=x, xticklabels=labels, ylabel="Strict record improvements per 100")
        ax.set_ylim(bottom=0)
    save(fig, "03_record_wins_per_100_evaluations", "Observed and GP-predicted record improvements",
         "First and last 100 BO steps. Predicted rates use the GP predictive observation model. Bars show mean ± sample SD.",
         "explainer")
    analysis.write_csv(plain, output / "tables" / "plain_metrics_per_seed.csv")
    analysis.write_csv(pd.DataFrame(counts), output / "tables" / "plot_counts.csv")
    return sorted(manifest, key=lambda figure: figure["png"])


def _histogram_rows(task, method, seed, stage, scores, counts, edges):
    for i, count in enumerate(counts):
        yield {"task": task, "method": method, "seed": seed, "stage": stage, "bin": i,
               "low": edges[i], "high": edges[i + 1], "count": int(count), "n_valid": len(scores),
               "percent": 100 * count / len(scores) if len(scores) else np.nan}
