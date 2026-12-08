"""Merge shard results and compute equal-weight paired seed statistics."""

import json
from collections import Counter
from statistics import mean, stdev

from pilot_data import csv_rows, digest_json, io_path, read_json, write_json

from anchor_archive import ARMS, require
from anchor_paths import HORIZONS, STEPS


def shard_path(output, item):
    return output / item["task"] / f"seed-{item['seed']}"


def optional_json(path, default):
    return read_json(path) if io_path(path).is_file() else default


def as_csv(rows):
    return [{key: json.dumps(value, separators=(",", ":"), sort_keys=True) if isinstance(value, (dict, list)) else value
             for key, value in row.items()} for row in rows]


def paired_at(item, paths, status, reason, horizon):
    row = {k: item[k] for k in ("task", "seed", "case_index", "planned")}
    row.update(horizon=horizon, shard_status=status, reason=reason, identical_first_choice=item.get("identical_first_choice"))
    complete = all(len(paths[arm]) > horizon for arm in ARMS)
    row["horizon_status"] = "paired" if complete else status
    for arm in ARMS:
        trace = paths[arm]
        row[f"{arm}_depth_completed"] = max(len(trace) - 1, 0)
        row[f"{arm}_gain"] = trace[horizon]["gain"] if len(trace) > horizon else None
        row[f"{arm}_first_improvement_depth"] = next((p["depth"] for p in trace[1:horizon + 1] if p["gain"] > 0), None)
    row["I_minus_C"] = row["I_gain"] - row["C_gain"] if complete else None
    return row


def task_statistics(inventory, paired):
    table = []
    for task in dict.fromkeys(item["task"] for item in inventory):
        planned = sum(item["planned"] for item in inventory if item["task"] == task)
        for horizon in HORIZONS:
            same_pairs = [row for row in paired if (row["task"], row["horizon"]) == (task, horizon)
                          and row["I_minus_C"] is not None]
            n = len(same_pairs)
            row = {"task": task, "horizon": horizon, "n_paired": n, "n_planned": planned}
            for variable in ("I_gain", "C_gain", "I_minus_C"):
                values = [pair[variable] for pair in same_pairs]
                row[f"{variable}_mean"] = mean(values) if n else None
                row[f"{variable}_sample_sd"] = stdev(values) if n > 1 else None
            row.update(I_wins=sum(pair["I_minus_C"] > 0 for pair in same_pairs),
                       ties=sum(pair["I_minus_C"] == 0 for pair in same_pairs),
                       C_wins=sum(pair["I_minus_C"] < 0 for pair in same_pairs))
            table.append(row)
    return table


def plot_trajectories(output, data):
    if not any(len(series) > 1 for _, _, series in data):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True, layout="constrained")
    for axis, task in zip(axes, ("drd2_docking", "scaffold_hop"), strict=True):
        for name, seed, series in data:
            if name == task and len(series) > 1:
                axis.plot(range(len(series)), series, label=f"Seed {seed}", linewidth=1.3)
        axis.axhline(0, color="0.55", linewidth=.7, zorder=0)
        axis.set(xlabel="Evaluation", xlim=(0, STEPS), title={"drd2_docking": "DRD2", "scaffold_hop": "Scaffold hop"}[task])
        if axis.get_legend_handles_labels()[0]:
            axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Paired gain difference (I − C)")
    fig.savefig(io_path(output / "paired_trajectories.png"), dpi=180)
    plt.close(fig)


def summarize(output, release):
    inventory = release["inventory"]
    paths_csv, paired, accounting, plot = [], [], [], []
    ledger = optional_json(output / "private" / "fresh_scores.json", {})
    for item in inventory:
        index = item["case_index"]
        folder = shard_path(output, item)
        progress = optional_json(folder / "progress.json", {})
        if progress:
            require(progress["release_key"] == release["release_key"], "Cannot combine progress from another release")
            require(progress["input_hashes"] == item["hashes"], "Cannot combine progress from another checkpoint")
            require(progress["input_key"] == digest_json(progress["settings"]), "Shard settings digest differs")
        paths = progress.get("paths", {arm: [] for arm in ARMS})
        status = progress.get("status", "not_started" if item["eligible"] else item["status"])
        reason = progress.get("reason", item["reason"])
        if status == "running":
            status, reason = "incomplete", "running_or_interrupted_without_final_status"
        identity = {key: item[key] for key in ("task", "seed", "case_index")}
        for arm in ARMS:
            paths_csv.extend({**identity, "branch": f"{arm}-first", **row,
                              "absolute_evaluation": item["checkpoint_evaluation"] + row["depth"],
                              "post_best": row["best"],
                              "snapshot_sha256": item["hashes"]["snapshot"], "original_bank_key": item["original_bank_key"],
                              "expanded_bank_key": progress.get("bank_key"), "input_key": progress.get("input_key")}
                             for row in paths[arm])
        for horizon in HORIZONS:
            paired.append(paired_at(item, paths, status, reason, horizon))
        plot.append((item["task"], item["seed"], [i["gain"] - c["gain"] for i, c in zip(paths["I"], paths["C"])]))
        generated = optional_json(folder / "generation.json", {}).get("attempts", [])
        measured = [record for record in ledger.values() if record["case_index"] == index]
        reveals = Counter(row["cache_status"] for arm in ARMS for row in paths[arm][1:])
        sessions = progress.get("sessions", [])
        fits = progress.get("fits", [])
        bank = optional_json(folder / "expanded_bank.json", {}) if progress else {}
        accounting.append({**identity, "status": status, "reason": reason,
                           "original_candidate_entries": item.get("original_bank_size"),
                           "expanded_candidate_entries": len(bank.get("content", {}).get("rows", [])) if bank else None,
                           "logical_evaluations": sum(reveals.values()), "archived_prefix_observations": item.get("checkpoint_evaluation"),
                           "original_raw_attempts": sum(info["raw"] for info in item.get("source_counts", {}).values()),
                           "committed_unrevealed": progress.get("pending"),
                           "gp_fit_attempts": len(fits), "gp_fits": sum(f["status"] == "completed" for f in fits),
                           "gp_fits_without_receipt": sum(f["status"] != "completed" for f in fits),
                           "archive_cache_reveals": reveals["archive_cache"], "shared_cache_reveals": reveals["shared_cache"],
                           "cache_hits": reveals["archive_cache"] + reveals["shared_cache"], "fresh_reveals": reveals["fresh"],
                           "fresh_oracle_attempts": len(measured),
                           "fresh_oracle_successes": sum(r["status"] == "scored" for r in measured),
                           "failed_oracle_attempts": sum(r["status"] == "failed" for r in measured),
                           "ambiguous_oracle_attempts": sum(r["status"] in ("reserved", "ambiguous") for r in measured),
                           "oracle_failure_details": [r for r in measured if r["status"] != "scored"],
                           "extension_attempts": len(generated),
                           "extension_by_source": {arm: dict(Counter(a["status"] for a in generated if a["source"] == arm)) for arm in ARMS},
                           "generation_failure_details": [a for a in generated if a["status"] != "generated"],
                           "acquired_by_arm": {arm: dict(Counter(r["origin"] for r in paths[arm][1:])) for arm in ARMS},
                           "wall_seconds": sum(s.get("ended_unix", s["last_update_unix"]) - s["started_unix"] for s in sessions),
                           "sessions": sessions, "backend": progress.get("settings", {}).get("runtime"),
                           "source_latent_readouts": progress.get("source_latent_readouts")})
    exit_status = 0 if all(row["status"] in ("complete", "planned_exclusion") for row in accounting) else 2
    total_keys = ("logical_evaluations", "original_raw_attempts", "gp_fit_attempts", "gp_fits", "gp_fits_without_receipt",
                  "archive_cache_reveals", "shared_cache_reveals", "cache_hits", "fresh_reveals", "fresh_oracle_attempts",
                  "fresh_oracle_successes", "failed_oracle_attempts", "ambiguous_oracle_attempts", "extension_attempts", "wall_seconds")
    n_planned = sum(item["planned"] for item in inventory)
    write_json(output / "accounting.json", {"release_key": release["release_key"],
               "status": "complete" if exit_status == 0 else "incomplete", "exit_status": exit_status,
               "plan": {"seed_pairs": n_planned, "branches": n_planned * 2, "logical_evaluations": n_planned * 2 * STEPS,
                        "gp_fits": n_planned * 2 * (STEPS - 1),
                        "added_candidate_entries_verified": sum(item.get("added_entries_planned", 0) for item in inventory)},
               "shards": accounting, "totals": {key: sum(row[key] for row in accounting) for key in total_keys}})
    csv_rows(output / "paths.csv", as_csv(paths_csv), (
        "task", "seed", "case_index", "branch", "depth", "absolute_evaluation", "canonical", "sources", "origin",
        "s_I", "s_C", "mean", "latent_std", "log_ei", "log_ei_status", "score", "pre_best", "post_best", "gain",
        "cache_status", "snapshot_sha256", "original_bank_key", "expanded_bank_key", "input_key"))
    csv_rows(output / "paired_gains.csv", paired)
    csv_rows(output / "task_summary.csv", task_statistics(inventory, paired))
    plot_trajectories(output, plot)
    print(f"Summary: {'complete' if exit_status == 0 else 'incomplete'}; exit {exit_status}")
    return exit_status
