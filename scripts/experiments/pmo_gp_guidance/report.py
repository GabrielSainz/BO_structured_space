"""Rebuild report tables and the single figure from the saved pilot rows."""

import csv
import json
from collections import defaultdict
from statistics import mean, stdev

from rdkit import DataStructs

from hdbo_benchmark.evaluation.metric_io import io_path, read_json
from design import TASKS, bit_fingerprints, check_design
from guidance import summarize_guidance
from offline import METHODS, metrics
from pilot_data import atomic_file, csv_rows


FLOATS = ("score", "gp", "nn", "gp_lower90", "gp_upper90", "training_mean")
INTS = ("fit_seed", "training_size", "training_evaluable", "global_train_evaluable", "local_train_evaluable")


def read_rows(path, *, predictions=False):
    with io_path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in FLOATS if predictions else ("score",):
            row[key] = float(row[key]) if row[key] else None
        if predictions:
            for key in INTS:
                row[key] = int(row[key])
    return rows


def score_metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["fit_id"], row["population"]].append(row)
    results = []
    for group in groups.values():
        pop = group[0]["population"]
        keys = ("fit_id", "task", "population", "condition", "fit_status", *INTS)
        base = {key: group[0][key] for key in keys}
        results.extend({**base, **metrics(group, method, shortlist=pop == "global")} for method in METHODS)
    return results


def aggregate_global(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["training_size"], row["method"]].append(row)
    aggregates = []
    measure = ("spearman", "mae", "top10_uplift", "training_mean_mae", "coverage90", "interval_width90")
    for (task, size, method), group in groups.items():
        summary = {"task": task, "task_label": TASKS[task], "training_size": size,
                   "method": method, "fits": len(group),
                   "evaluable_test_id_sets": len({r["comparable_id_sha256"] for r in group}),
                   "n_test_comparable_min": min(r["n_comparable"] for r in group),
                   "n_test_comparable_max": max(r["n_comparable"] for r in group)}
        for metric in measure:
            values = [r[metric] for r in group if r.get(metric) is not None]
            summary[f"{metric}_mean"] = mean(values) if values else None
            summary[f"{metric}_min"] = min(values) if values else None
            summary[f"{metric}_max"] = max(values) if values else None
            summary[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
            summary[f"{metric}_n"] = len(values)
        if method == "GP":
            baseline = {r["fit_id"]: r for r in groups[task, size, "1-NN"]}
            for metric in ("spearman", "mae", "top10_uplift"):
                differences = [r[metric] - baseline[r["fit_id"]][metric] for r in group
                               if r[metric] is not None and baseline[r["fit_id"]][metric] is not None]
                summary[f"{metric}_gp_minus_1nn"] = mean(differences) if differences else None
                summary[f"{metric}_gp_minus_1nn_n"] = len(differences)
        aggregates.append(summary)
    return aggregates


def high_similarity_pairs(keys, minimum=.80):
    ordered = sorted(keys)
    fps = bit_fingerprints(ordered)
    for i, left in enumerate(ordered[:-1]):
        scores = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        for j, score in enumerate(scores, i + 1):
            if score >= minimum:
                yield left, ordered[j], score


def cliff_counts(rows):
    comparable = [r for r in rows if r["gap"] is not None]
    cliffs = [r for r in comparable if r["gap"] >= .20]
    return {"high_similarity_pairs": len(rows), "comparable_pairs": len(comparable),
            "cliff_pairs": len(cliffs), "cliff_fraction": len(cliffs) / len(comparable) if comparable else None,
            "cliff_molecules": len({r[k] for r in cliffs for k in ("left", "right")}),
            "comparable_molecules": len({r[k] for r in comparable for k in ("left", "right")}),
            "largest_gap": max((r["gap"] for r in comparable), default=None),
            "coverage": "observed" if comparable else "insufficient_pair_coverage"}


def cliffs(bank, label_rows):
    groups = {"random_bank": [r["canonical"] for r in bank["molecules"] if r["partition"].startswith("global")]}
    groups.update({p["name"]: [m["canonical"] for m in p["members"]] for p in bank["panels"]})
    geometry = {name: list(high_similarity_pairs(ids)) for name, ids in groups.items()}
    labels = {(r["task"], r["canonical"]): r["score"] for r in label_rows}
    pairs, counts, examples = [], [], []
    for task in TASKS:
        by_population = {}
        for name, group in geometry.items():
            rows = []
            for a, b, sim in group:
                y, z = labels[task, a], labels[task, b]
                rows.append({"task": task, "population": name, "left": a, "right": b,
                             "similarity": sim, "left_score": y, "right_score": z,
                             "gap": abs(y - z) if y is not None and z is not None else None})
            by_population[name] = rows
            pairs.extend(rows)
        enriched = [r for name, rows in by_population.items() if name != "random_bank" for r in rows]
        by_population["enriched_panels"] = enriched
        counts.extend({"task": task, "task_label": TASKS[task], "population": name, **cliff_counts(rows)}
                      for name, rows in by_population.items())
        ranked = sorted((r for r in by_population["random_bank"] + enriched
                         if r["gap"] is not None and r["gap"] >= .20),
                        key=lambda r: (-r["gap"], r["left"], r["right"]))
        examples.extend(dict(r, rank=i) for i, r in enumerate(ranked[:3], 1))
    return pairs, counts, examples


def heldout_gaps(predictions, pairs):
    """Audit the budget-300 GP only on score cliffs with both endpoints held out."""
    groups = defaultdict(dict)
    for row in predictions:
        if row["training_size"] == 300 and row["fit_seed"] == 1:
            groups[row["task"], row["population"], row["condition"]][row["canonical"]] = row["gp"]
    result, output = [], []
    cliff_groups = defaultdict(list)
    for pair in pairs:
        if pair["gap"] is not None and pair["gap"] >= .20:
            pop = "global" if pair["population"] == "random_bank" else pair["population"]
            cliff_groups[pair["task"], pop].append(pair)
    for (task, pop, condition), group in groups.items():
        gaps = []
        for pair in cliff_groups.get((task, pop), []):
            a, b = group.get(pair["left"]), group.get(pair["right"])
            if a is not None and b is not None:
                gap = abs(a - b)
                gaps.append((gap, pair["gap"]))
                output.append(dict(pair, condition=condition, fit_seed=1, training_size=300, gp_gap=gap))
        result.append({"task": task, "population": pop, "condition": condition, "n_cliff_pairs": len(gaps),
                       "status": "exploratory" if len(gaps) >= 5 else "insufficient_heldout_cliffs",
                       "mean_gp_gap": mean(a for a, _ in gaps) if len(gaps) >= 5 else None,
                       "mean_true_gap": mean(b for _, b in gaps) if len(gaps) >= 5 else None})
    return result, output


def region_and_cliff_table(regional, counts, bank):
    coverage = {"panels_selected": len(bank["panels"]), "panels_target": 3,
                "sampled_centers": len(bank["candidate_centers"]),
                "initial_centers_with_enough_neighbors":
                    bank["panel_selection_rounds"][0]["centers_with_enough_neighbors"],
                "max_initial_qualifying_neighbors": bank["panel_selection_rounds"][0]["max_available_neighbors"]}
    lookup = {(r["task"], r["population"], r["condition"], r["method"]): r
              for r in regional if r["fit_seed"] == 1}
    rows = []
    for (task, panel, condition, method), gp in lookup.items():
        if condition != "global" or method != "GP":
            continue
        nn = lookup[task, panel, "global", "1-NN"]
        local = lookup[task, panel, "allocated", "GP"]
        paired = (gp["comparable_id_sha256"] == local["comparable_id_sha256"]
                  and gp["training_evaluable"] == local["training_evaluable"] == 300
                  and gp["n_comparable"] > 0)
        row = {"diagnostic": "regional_prediction", "task": task, "task_label": TASKS[task],
               "population": panel, **coverage, "test_n": gp["n_test"],
               "test_n_labeled": gp["n_labeled"], "test_n_comparable_global": gp["n_comparable"],
               "test_n_comparable_allocated": local["n_comparable"],
               "test_score_min": gp["labeled_test_min"], "test_score_max": gp["labeled_test_max"],
               "global_train_n": gp["training_evaluable"], "allocated_train_n": local["training_evaluable"],
               "allocated_nearby_n": local["local_train_evaluable"],
               "budget_300_comparable": paired, "allocated_fit_status": local["fit_status"]}
        for metric in ("spearman", "mae"):
            row[f"gp_global_{metric}"] = gp[metric]
            row[f"nn_global_{metric}"] = nn[metric]
            row[f"gp_allocated_{metric}"] = local[metric]
            row[f"gp_allocated_minus_global_{metric}"] = (local[metric] - gp[metric]
                if paired and gp[metric] is not None and local[metric] is not None else None)
        rows.append(row)
    rows.extend({"diagnostic": "score_cliffs", **coverage, **r} for r in counts
                if r["population"] in ("random_bank", "enriched_panels"))
    return rows


def figure(aggregates, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, grid = plt.subplots(2, 3, figsize=(10, 5.9), sharex=True, sharey=True, layout="constrained")
    colors = {"GP": "#006f70", "1-NN": "#a24a00"}
    for ax, (task, title) in zip(grid.flat, TASKS.items()):
        ax.axhline(0, color=".7", linewidth=.8)
        for method, color in colors.items():
            data = sorted((r for r in aggregates if r["task"] == task and r["method"] == method),
                          key=lambda r: r["training_size"])
            x = np.array([r["training_size"] for r in data])
            y = np.array([r["spearman_mean"] for r in data], dtype=float)
            ax.plot(x, y, marker="o", color=color, label=method)
            for size, row in zip(x, data, strict=True):
                if row["spearman_n"] > 1:
                    ax.vlines(size, row["spearman_min"], row["spearman_max"], color=color, alpha=.55)
        ax.set_title(title, fontsize=11)
        ax.set(xscale="log", ylim=(-1.04, 1.04), xticks=[80, 300, 800], xticklabels=["80", "300", "800"])
        ax.tick_params(labelbottom=True)
        ax.grid(axis="y", alpha=.2)
    legend_ax = grid.flat[-1]
    legend_ax.axis("off")
    handles, labels = grid.flat[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", frameon=False, title="Surrogate")
    fig.suptitle("Score ranking on the locked GuacaMol test set", weight="bold")
    fig.supxlabel("Planned training labels")
    fig.supylabel("Held-out Spearman correlation")
    with atomic_file(output, "wb") as stream:
        fig.savefig(stream, format="png", dpi=180)
    plt.close(fig)


def report_offline(run, *, smoke=False):
    stage = run / ("smoke" if smoke else "main")
    completed = read_json(stage / "completed.json")
    bank = read_json(run / "bank.json")
    check_design(bank)
    if completed["status"] != "complete" or bank["design_sha256"] != completed["design_sha256"]:
        raise ValueError("Offline stage is incomplete or references a different split")
    predictions = read_rows(stage / "predictions.csv", predictions=True)
    rows = score_metrics(predictions)
    for row in rows:
        for key in ("label_missing_ids", "method_missing_ids", "top10_ids"):
            if key in row:
                row[key] = json.dumps(row[key], ensure_ascii=False)
    global_rows = [r for r in rows if r["population"] == "global"]
    csv_rows(stage / "heldout_by_fit.csv", global_rows)
    if smoke:
        return
    aggregates = aggregate_global(global_rows)
    csv_rows(stage / "heldout_aggregate.csv", aggregates)
    regional = [r for r in rows if r["population"] != "global"]
    csv_rows(stage / "regional_by_fit.csv", regional)
    pairs, counts, examples = cliffs(bank, read_rows(stage / "labels.csv"))
    csv_rows(stage / "high_similarity_pairs.csv", pairs,
             ("task", "population", "left", "right", "similarity", "left_score", "right_score", "gap"))
    csv_rows(stage / "cliff_counts.csv", counts)
    csv_rows(stage / "cliff_examples.csv", examples,
             ("task", "rank", "population", "left", "right", "left_score", "right_score", "similarity", "gap"))
    gap_counts, gap_pairs = heldout_gaps(predictions, pairs)
    csv_rows(stage / "heldout_cliff_gap_counts.csv", gap_counts)
    csv_rows(stage / "heldout_cliff_gaps.csv", gap_pairs,
             ("task", "population", "condition", "left", "right", "gap", "gp_gap"))
    summary = run / "summary"
    csv_rows(summary / "region_cliffs.csv", region_and_cliff_table(regional, counts, bank))
    figure(aggregates, summary / "heldout_spearman.png")


def report_guidance(run):
    rows = [summarize_guidance(run / "guidance" / task) for task in ("drd2_docking", "scaffold_hop")
            if io_path(run / "guidance" / task / "status.json").exists()]
    if rows:
        csv_rows(run / "summary" / "guidance.csv", [dict(r, task_label=TASKS[r["task"]]) for r in rows])
