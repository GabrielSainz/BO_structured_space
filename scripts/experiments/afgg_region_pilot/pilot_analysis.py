"""Label-blind nomination, regional availability and paired fixed-bank analysis."""

from collections import Counter
from math import isfinite, sqrt
from statistics import mean, stdev

import numpy as np
from hdbo_benchmark.evaluation.metric_io import digest_json, read_json, write_json

from pilot_data import chemical, membership

POLICIES = ("I", "C", "pooled")
HORIZONS = (1, 5, 10)


def clean_bank(rows):
    selected, losses = {}, Counter()
    for row in rows:
        key = row["canonical"]
        if row["processor_substitution"]:
            losses["substitution"] += 1
        elif not row["valid"] or key is None:
            losses["invalid"] += 1
        elif row["seen"]:
            losses["previously_seen"] += 1
        elif key in selected:
            selected[key]["contributing_draw_ids"].append(row["draw_id"])
            losses["duplicate"] += 1
        else:
            selected[key] = {**row, "contributing_draw_ids": [row["draw_id"]]}
    return list(selected.values()), dict(losses)


def best_candidate(candidates, values=None):
    if values is None:
        values = [-float("inf") if row.get("log_ei_status") == "-inf" else row["log_ei"] for row in candidates]
    eligible = [(row, float(value)) for row, value in zip(candidates, values, strict=True)
                if value is not None and (isfinite(value) or float(value) == -float("inf"))]
    return max(eligible, key=lambda pair: pair[1], default=(None, None))


def nominations(bank, threshold=.50):
    buckets = {region: [] for region in POLICIES}
    for row in bank:
        dest = membership(row["s_I"], row["s_C"], threshold)["destination"]
        if dest in ("I", "C"):
            buckets[dest].append(row)
        buckets["pooled"].append(row)
    return {region: best_candidate(rows)[0] for region, rows in buckets.items()}


def availability(bank, report, nominees):
    if report["center_reason"]:
        return report["center_reason"]
    if not nominees["I"] or not nominees["C"]:
        missing = [region for region in ("I", "C") if nominees[region] is None]
        return "no_rankable_nominee_" + "_".join(missing)
    if len(bank) < 20:
        return "fewer_than_20_unique_eligible"
    return None


def count_pool(rows):
    bank, losses = clean_bank(rows)
    return {"raw_count": len(rows), "valid_count": sum(row["valid"] for row in rows),
            "seen_count": sum(row["seen"] for row in rows), "losses": losses, "eligible_count": len(bank),
            "raw_destinations": dict(Counter(row["destination"] for row in rows)),
            "valid_destinations": dict(Counter(row["destination"] for row in rows if row["valid"])),
            "eligible_destinations": dict(Counter(row["destination"] for row in bank)),
            "raw_overlap": sum(bool(row["near_I"] and row["near_C"]) for row in rows),
            "eligible_overlap": sum(bool(row["near_I"] and row["near_C"]) for row in bank),
            "rankable_count": sum(row["log_ei"] is not None for row in bank)}


def proposal_audit(rows):
    source_pools = {region: [r for r in rows if r["source_region"] == region] for region in ("I", "C")}
    by_source = []
    for source, pool in source_pools.items():
        for n in (1, 5, 10, 20):
            by_source.append({"source": source, "requested_draws": n, "source_available": bool(pool),
                              **count_pool(pool[:n])})
    allocations = []
    for n in (10, 20):
        for i, c in ((n, 0), (n // 2, n // 2), (0, n)):
            pool = source_pools["I"][:i] + source_pools["C"][:c]
            allocations.append({"I_attempts": i, "C_attempts": c, "requested_draws": n,
                                "reason": "source_unavailable" if len(pool) < n else None, **count_pool(pool)})
    return {"prefixes": by_source, "equal_budget_allocations": allocations,
            "master": count_pool(rows)}


def locality_yields(rows):
    groups = {}
    for row in rows:
        key = (row["experiment"], row["bridge_steps"], row["source_region"], row["weight"])
        groups.setdefault(key, []).append(row)
    output = []
    for (experiment, steps, source, weight), group in groups.items():
        valid = [r for r in group if r["valid"]]
        eligible, _ = clean_bank(group)
        sims = [r[f"s_{source}"] for r in valid if r[f"s_{source}"] is not None]
        novel = sum(bool(r[f"near_{source}"]) for r in eligible)
        repeats = sum(r["canonical"] == r["source_identity"] for r in valid)
        starts = [r["decoded_start"][f"s_{source}"] for r in group
                  if r["decoded_start"]["valid"] and r["decoded_start"][f"s_{source}"] is not None]
        output.append({"experiment": experiment, "bridge_steps": steps, "source": source, "weight": weight,
                       "attempts": len(group), "valid": len(valid), "invalid": len(group) - len(valid),
                       "comparable_endpoint_count": len(sims), "endpoint_tanimoto_mean": mean(sims) if sims else None,
                       "endpoint_tanimoto_median": float(np.median(sims)) if sims else None,
                       "endpoint_tanimoto_min": min(sims) if sims else None,
                       "endpoint_tanimoto_max": max(sims) if sims else None,
                       "comparable_start_count": len(starts),
                       "start_tanimoto_mean": mean(starts) if starts else None,
                       "exact_anchor_repeats": repeats, "exact_repeat_fraction": repeats / len(group),
                       "distinct_unseen_analogues": novel, "analogue_yield": novel / len(group),
                       "endpoint_oracle_calls": 0})
    return output


def save_labels(bank, ledger_path, task, attempt_cap, distinct_cap):
    from pilot_runtime import new_oracle, oracle_provenance, scalar_oracle
    if not bank:
        return {"effective_distinct_labels": 0, "new_attempts": 0, "cache_hits": 0, "status": "empty_bank"}
    provenance = oracle_provenance(task)
    ledger = read_json(ledger_path) if ledger_path.exists() else {"provenance": provenance, "attempts": []}
    if ledger["provenance"] != provenance:
        raise ValueError("Label ledger provenance mismatch")
    attempts = ledger["attempts"]
    initial_count = len(attempts)
    attempted = {r["canonical"] for r in attempts}
    if initial_count > attempt_cap or len(attempted) > distinct_cap:
        raise ValueError("Label caps are below the attempts already reserved")
    scored = {r["canonical"]: r["score"] for r in attempts if r["status"] == "scored"}
    hits = 0
    oracle = None
    errors = []
    for row in bank:
        key, raw = row["canonical"], row["oracle_input"]
        if chemical(raw)[0] != key or key is None:
            raise ValueError("Cannot verify endpoint identity before labeling")
        if key in scored:
            hits += 1
            continue
        if len(attempts) >= attempt_cap or (key not in attempted and len(attempted) >= distinct_cap):
            continue
        if oracle is None:
            oracle = new_oracle(task, attempt_cap - len(attempts))
        entry = {"canonical": key, "oracle_input": raw, "status": "reserved", "score": None}
        attempts.append(entry)
        attempted.add(key)
        write_json(ledger_path, ledger)
        try:
            score = scalar_oracle(oracle, raw)
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            errors.append(entry["error"])
        else:
            entry.update(status="scored", score=score)
            scored[key] = score
        write_json(ledger_path, ledger)
    labels = {row["canonical"]: scored[row["canonical"]] for row in bank if row["canonical"] in scored}
    return {"provenance_key": digest_json(provenance), "effective_distinct_labels": len(labels),
            "new_attempts": len(attempts) - initial_count, "total_attempts": len(attempts),
            "total_distinct_attempted": len(attempted), "cache_hits": hits,
            "failed_attempts": sum(r["status"] == "failed" for r in attempts),
            "unresolved_reservations": sum(r["status"] == "reserved" for r in attempts), "errors": errors,
            "status": "complete" if len(labels) == len(bank) else "incomplete_labels"}


def sealed_revealer(ledger_path, bank):
    """Expose one selected identity at a time to the branch runner."""
    ledger = read_json(ledger_path) if ledger_path.exists() else {"attempts": []}
    allowed = {r["canonical"] for r in bank}
    scores = {}
    for row in ledger["attempts"]:
        if row["status"] == "scored" and row["canonical"] in allowed:
            if chemical(row["oracle_input"])[0] != row["canonical"] or not isfinite(row["score"]):
                raise ValueError("Invalid cached label identity or value")
            scores[row["canonical"]] = row["score"]
    return scores.__getitem__, len(scores)


def ranking_results(rows, bank, reveal, best):
    results = []

    def summarize(label, subset, threshold):
        first, _ = best_candidate(subset)
        gains = []
        for candidate in subset:
            try:
                gains.append(max(reveal(candidate["canonical"]) - best, 0))
            except KeyError:
                continue
        try:
            winner_gain = max(reveal(first["canonical"]) - best, 0) if first else None
        except KeyError:
            winner_gain = None
        oracle_best = max(gains) if gains and len(gains) == len(subset) else None
        results.append({"subset": label, "threshold": threshold, "eligible_count": len(subset),
                        "labels_available": len(gains), "log_ei_nominee": first["canonical"] if first else None,
                        "oracle_best_gain": oracle_best, "log_ei_winner_gain": winner_gain,
                        "ranking_gap": oracle_best - winner_gain if oracle_best is not None
                        and winner_gain is not None else None})

    for threshold in (.40, .50, .60):
        for region in ("I", "C", "outside_pair"):
            summarize(region, [r for r in bank if membership(r["s_I"], r["s_C"], threshold)["destination"]
                               == region], threshold)
        summarize("pooled", bank, threshold)
    for region in ("I", "C"):
        for n in (1, 5, 10, 20):
            subset, _ = clean_bank([r for r in rows if r["source_region"] == region][:n])
            summarize(f"{region}{n}", subset, .50)
    for n in (10, 20):
        subset, _ = clean_bank([r for r in rows if r["position_within_source"] <= n // 2])
        summarize(f"I{n // 2}+C{n // 2}", subset, .50)
    return results


def branch_paths(bank, nominees, prefix, predict, reveal, horizon=10):
    """predict only receives prefix and past assays, plus remaining unlabeled rows."""
    trajectories = {}
    b_t = max(y for _, y in prefix)
    first_incumbent = next(key for key, y in prefix if y == b_t)
    for name in POLICIES:
        first = nominees[name]
        # Independent containers for each fork. A stable prefix/bank order breaks ties.
        observed, used, best, incumbent = [], set(), b_t, first_incumbent
        trace = [{"depth": 0, "best": best, "gain": 0, "incumbent": incumbent}]
        for depth in range(1, horizon + 1):
            if depth == 1:
                choice, log_ei = first, first["log_ei"]
            else:
                remaining = [row for row in bank if row["canonical"] not in used]
                choice, log_ei = best_candidate(remaining, predict(tuple(observed), remaining, depth))
            if choice is None:
                raise RuntimeError(f"No rankable remaining molecule at branch depth {depth}")
            key = choice["canonical"]
            score = reveal(key)
            observed.append((choice["draw_id"], score))
            used.add(key)
            if score > best:
                best, incumbent = score, key
            trace.append({"depth": depth, "candidate": key, "oracle_input": choice["oracle_input"],
                          "draw_id": choice["draw_id"], "source_region": choice["source_region"],
                          "source_anchor_id": choice["source_anchor_id"], "destination": choice["destination"],
                          "log_ei": log_ei, "score": score, "best": best, "gain": best - b_t,
                          "incumbent": incumbent})
        trajectories[name] = trace
    return trajectories


def comparisons(paths, nominees):
    output = []
    for left, right in (("I", "pooled"), ("I", "C"), ("C", "pooled")):
        agrees = (nominees[left]["canonical"] == nominees[right]["canonical"]
                  if nominees[left] and nominees[right] else None)
        for depth in HORIZONS:
            output.append({"left": left, "right": right, "horizon": depth, "first_actions_agree": agrees,
                           "difference": paths[left][depth]["gain"] - paths[right][depth]["gain"]
                           if paths else None})
    return output


def aggregate(records, tasks, seeds):
    from scipy.stats import t as student_t
    effects = []
    for low_contact_only in (True, False):
        for disagreements_only in (False, True):
            for left, right in (("I", "pooled"), ("I", "C"), ("C", "pooled")):
                for horizon in HORIZONS:
                    by_task = {}
                    for task in tasks:
                        values = {}
                        for run in records:
                            if run["task"] != task or (low_contact_only and not run.get("low_contact")):
                                continue
                            for row in run.get("contrasts", []):
                                if (row["left"], row["right"], row["horizon"]) != (left, right, horizon):
                                    continue
                                if row["difference"] is not None and not (
                                    disagreements_only and row["first_actions_agree"]
                                ):
                                    values[run["seed"]] = row["difference"]
                        by_task[task] = values
                    group = {"left": left, "right": right, "horizon": horizon,
                             "low_contact_only": low_contact_only, "disagreements_only": disagreements_only,
                             "practical_effect": .01}

                    def stats(values):
                        n = len(values)
                        m = mean(values) if n else None
                        se = stdev(values) / sqrt(n) if n > 1 else None
                        return {"n_seeds": n, "mean": m, "paired_seed_se": se,
                                "exploratory_95_ci": [m - student_t.ppf(.975, n - 1) * se,
                                                      m + student_t.ppf(.975, n - 1) * se] if se is not None else None}

                    for task, values in by_task.items():
                        effects.append({**group, "task": task, **stats(list(values.values())),
                                        "seed_values": values, "missing_or_excluded_seeds": sorted(set(seeds) - values.keys())})
                    if len(tasks) > 1:
                        estimate = mean(mean(v.values()) for v in by_task.values()) if all(by_task.values()) else None
                        # Resample seed IDs jointly across tasks to retain paired dependence.
                        unique = sorted(set().union(*(v.keys() for v in by_task.values())))
                        sampled = []
                        if estimate is not None and all(len(v) > 1 for v in by_task.values()):
                            rng = np.random.default_rng(20261205)
                            for draw in rng.choice(unique, (2000, len(unique)), replace=True):
                                cells = [[v[s] for s in draw if s in v] for v in by_task.values()]
                                if all(cells):
                                    sampled.append(mean(mean(cell) for cell in cells))
                        effects.append({**group, "task": "equal_weight_tasks", "mean": estimate,
                                        "n_seeds": len(unique),
                                        "exploratory_95_ci": np.quantile(sampled, [.025, .975]).tolist()
                                        if sampled else None, "uncertainty": "seed_cluster_bootstrap",
                                        "bootstrap_draws_estimable": len(sampled)})
    return effects

