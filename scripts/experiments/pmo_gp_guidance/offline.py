"""Score the fixed design once and fit the native GP and shared-feature 1-NN."""

import importlib.metadata
import json
import math
import sqlite3
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch
from gauche.kernels.fingerprint_kernels.tanimoto_kernel import batch_tanimoto_sim

from hdbo_benchmark.evaluation.metric_io import digest_json, io_path, read_json, write_json
from hdbo_benchmark.solvers import afgg_seqflow as native
from poli.core.util.seeding import seed_python_numpy_and_torch

from design import ORDER_SEEDS, TASKS, offline_reference, prepare
from pilot_data import csv_rows, sha
from pilot_runtime import new_oracle, oracle_provenance, scalar_oracle


Z90 = NormalDist().inv_cdf(.95)
METHODS = {"gp": "GP", "nn": "1-NN"}


class Labels:
    """Commit a reservation before every call and reuse all successful labels."""

    def __init__(self, path):
        self.db = sqlite3.connect(str(io_path(path)))
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS provenance (id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, task TEXT NOT NULL, provenance TEXT NOT NULL,
                canonical TEXT NOT NULL, stage TEXT NOT NULL, partition TEXT NOT NULL,
                status TEXT NOT NULL, score REAL, error TEXT,
                time_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE UNIQUE INDEX IF NOT EXISTS successful_label
                ON events(task, provenance, canonical) WHERE status = 'scored';
        """)

    def score(self, task, keys, partitions, stage, provenance):
        key = digest_json(provenance)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO provenance VALUES (?, ?)",
                            (key, json.dumps(provenance, sort_keys=True)))
        result = {}
        oracle = None
        for canonical in keys:
            past = self.db.execute(
                "SELECT score FROM events WHERE task=? AND provenance=? AND canonical=? AND status='scored'",
                (task, key, canonical)).fetchone()
            status, score = ("cache_hit", past["score"]) if past is not None else ("reserved", None)
            if past is None and oracle is None:
                oracle = new_oracle(task, len(keys))
            with self.db:
                event = self.db.execute(
                    """INSERT INTO events(task, provenance, canonical, stage, partition, status, score)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (task, key, canonical, stage, partitions[canonical], status, score)).lastrowid
            if status == "reserved":
                try:
                    score = scalar_oracle(oracle, canonical)
                    if not 0 <= score <= 1:
                        raise ValueError(f"Score outside the prespecified [0, 1] scale: {score}")
                except Exception as exc:
                    with self.db:
                        self.db.execute("UPDATE events SET status='failed', error=? WHERE id=?",
                                        (f"{type(exc).__name__}: {exc}", event))
                    continue
                with self.db:
                    self.db.execute("UPDATE events SET status='scored', score=? WHERE id=?", (score, event))
            result[canonical] = score
        return result

    def export(self, run):
        events = [dict(row) for row in self.db.execute("SELECT * FROM events ORDER BY id")]
        csv_rows(run / "label_events.csv", events, ("id", "task", "canonical", "status"))
        summaries = []
        strata = sorted({(r["stage"], r["task"], r["provenance"], r["partition"].split("_")[0])
                         for r in events})
        for stage, task, key, group in strata:
            rows = [r for r in events if (r["stage"], r["task"], r["provenance"]) == (stage, task, key)
                    and r["partition"].split("_")[0] == group]
            counts = {status: sum(r["status"] == status for r in rows)
                      for status in ("scored", "failed", "reserved", "cache_hit")}
            summaries.append({"stage": stage, "task": task, "provenance": key, "population": group,
                              "distinct_successful_labels": counts["scored"],
                              "calls_started": counts["scored"] + counts["failed"] + counts["reserved"],
                              "failed_calls": counts["failed"], "unresolved_reservations": counts["reserved"],
                              "cache_hits": counts["cache_hit"],
                              "new_zero_scores": sum(r["status"] == "scored" and r["score"] == 0 for r in rows),
                              "cached_zero_hits": sum(r["status"] == "cache_hit" and r["score"] == 0 for r in rows)})
        csv_rows(run / "label_accounting.csv", summaries)


def provenance_for(task):
    proven = oracle_provenance(task)
    poli = importlib.metadata.distribution("poli-core")
    registration = Path(poli.locate_file(f"poli/objective_repository/{task}/register.py"))
    return {**proven, "poli_registration_sha256": sha(registration),
            "input": "canonical isomeric SMILES", "expected_range": [0, 1]}


def fit_gp(ref, x, y, seed):
    seed_python_numpy_and_torch(seed)
    with native._double_precision_defaults():
        return ref.fit_gp(x, y).eval()


@torch.no_grad()
def gp_predictions(model, queries):
    posterior = model.posterior(queries, observation_noise=True)
    mean = model.posterior(queries, observation_noise=False).mean.flatten()
    half_width = Z90 * posterior.variance.flatten().sqrt()
    return mean.tolist(), (mean - half_width).tolist(), (mean + half_width).tolist()


@torch.no_grad()
def nearest(train_ids, x, y, queries):
    order = sorted(range(len(train_ids)), key=train_ids.__getitem__)
    scores = batch_tanimoto_sim(queries, x[order])
    similarity, positions = scores.max(dim=1)
    index = [order[j] for j in positions.tolist()]
    return y[index].tolist(), [train_ids[j] for j in index], similarity.tolist()


def fit_plan(bank, smoke):
    orders = bank["training_orders"]
    global_test = bank["test"][:20] if smoke else bank["test"]
    regional_test = {p["name"]: [m["canonical"] for m in p["members"] if m["split"] == "test"]
                     for p in bank["panels"]}
    sizes = {80: (1,)} if smoke else {80: ORDER_SEEDS, 300: ORDER_SEEDS, 800: (1,)}
    for size, seeds in sizes.items():
        for seed in seeds:
            tests = {"global": global_test}
            if size == 300:
                tests.update(regional_test)
            yield "global", size, seed, orders[str(seed)][:size], tests
    local = [m["canonical"] for p in bank["panels"] for m in p["members"] if m["split"] == "train"]
    if local and not smoke:
        yield "allocated", 300, 1, orders["1"][:300 - len(local)] + local, regional_test


def run_fit(ref, bank, run, task, labels, features, fit, oracle_key, partitions):
    condition, size, seed, requested, tests = fit
    train = [key for key in requested if key in labels]
    comparable = set(bank["training_orders"]["1"][:300]) | set(requested)
    parity = condition != "allocated" or len(train) == size and comparable <= labels.keys()
    fit_id = f"{task}-{condition}-{size}-{seed}"
    test_ids = [key for keys in tests.values() for key in keys]
    if len(set(requested)) != size or set(requested) & set(test_ids):
        raise ValueError(f"Invalid allocation for {fit_id}")
    inputs = {"design": bank["design_sha256"], "oracle": oracle_key, "fit_id": fit_id,
              "offline_code_sha256": ref.provenance["runner_sha256"]["offline.py"],
              "training": [[key, labels.get(key)] for key in requested],
              "test": {key: labels.get(key) for key in test_ids}, "budget_parity": parity}
    fit_key = digest_json(inputs)
    path = run / "fits" / f"{fit_id}-{fit_key[:16]}.json"
    if io_path(path).exists():
        return read_json(path)
    print(f"{fit_id}: training labels {len(train)}/{size}, test queries {len(test_ids)}", flush=True)
    fit_status = ("budget_parity_unavailable" if not parity else
                  "insufficient_training_labels" if len(train) < 2 else "fit")
    metadata = {"task": task, "fit_id": fit_id, "fit_seed": seed, "condition": condition,
                "training_size": size, "training_evaluable": len(train), "fit_status": fit_status,
                "global_train_evaluable": sum(partitions[k] == "global_train" for k in train),
                "local_train_evaluable": sum(partitions[k] != "global_train" for k in train),
                "training_mean": float(np.mean([labels[k] for k in train])) if train else None}
    rows = [dict(metadata, population=pop, canonical=key, score=labels.get(key), gp=None, nn=None,
                 gp_lower90=None, gp_upper90=None, nn_canonical=None, nn_similarity=None)
            for pop, keys in tests.items() for key in keys]
    if fit_status == "fit":
        x = torch.stack([features[key] for key in train])
        y = x.new_tensor([labels[key] for key in train])
        query = torch.stack([features[key] for key in test_ids])
        model = fit_gp(ref, x, y, seed)
        gp, lo, hi = gp_predictions(model, query)
        nn, neighbor, similarity = nearest(train, x, y, query)
        for row, mean, lower, upper, baseline, identity, sim in zip(
                rows, gp, lo, hi, nn, neighbor, similarity, strict=True):
            row.update(gp=mean, nn=baseline, gp_lower90=lower, gp_upper90=upper,
                       nn_canonical=identity, nn_similarity=sim)
        metadata.update(gp_noise_standardized=float(model.likelihood.noise.item()),
                        gp_outputscale=float(model.covar_module.outputscale.item()))
    result = {"fit_key": fit_key, "fit": metadata, "inputs": inputs, "predictions": rows}
    write_json(path, result)
    return read_json(path)


def is_finite(value):
    return value is not None and math.isfinite(value)


def spread(values):
    return (min(values), max(values), len(set(values))) if values else (None, None, 0)


def centered_midranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - (counts - 1) / 2)[inverse]
    return ranks - ranks.mean()


def metrics(rows, method, *, shortlist, common=True):
    expected = [r for r in rows if is_finite(r["score"])]
    own = [r for r in expected if is_finite(r.get(method))]
    selected = [r for r in own if all(is_finite(r.get(m)) for m in METHODS)] if common else own
    scores = [r["score"] for r in selected]
    predictions = [r[method] for r in selected]
    smin, smax, suniq = spread(scores)
    pmin, pmax, puniq = spread(predictions)
    spearman = None
    if suniq > 1 and puniq > 1:
        a, b = centered_midranks(scores), centered_midranks(predictions)
        spearman = float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))
    reason = (None if spearman is not None else "fewer_than_two_comparable" if len(scores) < 2
              else "constant_score_and_prediction" if suniq == puniq == 1
              else "constant_score" if suniq == 1 else "constant_prediction")
    label_ids = {r["canonical"] for r in expected}
    own_ids = {r["canonical"] for r in own}
    selected_ids = {r["canonical"] for r in selected}
    result = {
        "method": METHODS[method], "n_test": len(rows), "n_labeled": len(expected),
        "n_method_evaluable": len(own), "n_comparable": len(selected),
        "label_missing_ids": sorted({r["canonical"] for r in rows} - label_ids),
        "method_missing_ids": sorted(label_ids - own_ids), "comparable_id_sha256": digest_json(sorted(selected_ids)),
        "spearman": spearman, "undefined_spearman": reason,
        "label_min": smin, "label_max": smax, "label_unique": suniq,
        "labeled_test_min": min((r["score"] for r in expected), default=None),
        "labeled_test_max": max((r["score"] for r in expected), default=None),
        "prediction_min": pmin, "prediction_max": pmax, "prediction_unique": puniq,
        "mae": float(np.mean(np.abs(np.subtract(scores, predictions)))) if scores else None,
    }
    if shortlist:
        training_mean = rows[0]["training_mean"]
        top = sorted(selected, key=lambda r: (-r[method], r["canonical"]))[:10] if len(scores) >= 10 else []
        result.update(
            top10_uplift=float(np.mean([r["score"] for r in top]) - np.mean(scores)) if top else None,
            top10_ids=[r["canonical"] for r in top],
            training_mean_mae=(float(np.mean(np.abs(np.subtract(scores, training_mean))))
                               if scores and training_mean is not None and method == "gp" else None))
    if method == "gp":
        intervals = [r for r in selected if is_finite(r["gp_lower90"]) and is_finite(r["gp_upper90"])]
        result.update(
            n_intervals=len(intervals),
            coverage90=float(np.mean([r["gp_lower90"] <= r["score"] <= r["gp_upper90"]
                                      for r in intervals])) if intervals else None,
            interval_width90=float(np.mean([r["gp_upper90"] - r["gp_lower90"] for r in intervals]))
            if intervals else None)
    return result


def run_stage(root, run, *, smoke):
    ref = offline_reference(root)
    bank = prepare(root, run, ref)
    stage = "smoke" if smoke else "main"
    output = run / stage
    tasks = ("albuterol_similarity",) if smoke else tuple(TASKS)
    partitions = {row["canonical"]: row["partition"] for row in bank["molecules"]}
    array = np.load(io_path(run / "features.npy"), allow_pickle=False)
    features = dict(zip(partitions, torch.from_numpy(array), strict=True))
    keys = bank["training_orders"]["1"][:80] + bank["test"][:20] if smoke else list(partitions)
    proven = {task: provenance_for(task) for task in tasks}
    write_json(output / "completed.json", {"stage": stage, "status": "in_progress"})
    cache = Labels(run / "labels.sqlite3")
    try:
        scores = {task: cache.score(task, keys, partitions, stage, proven[task]) for task in tasks}
    finally:
        cache.export(run)
        cache.db.close()
    csv_rows(output / "labels.csv",
             [{"task": task, "canonical": key, "partition": partitions[key], "score": scores[task].get(key),
               "oracle_provenance": digest_json(proven[task])} for task in tasks for key in keys])
    fits = [run_fit(ref, bank, output, task, scores[task], features, fit, digest_json(proven[task]), partitions)
            for task in tasks for fit in fit_plan(bank, smoke)]
    csv_rows(output / "fits.csv", [fit["fit"] for fit in fits])
    csv_rows(output / "predictions.csv", [row for fit in fits for row in fit["predictions"]])
    write_json(output / "completed.json", {"stage": stage, "status": "complete", "oracle_provenance": proven,
                                           "design_sha256": bank["design_sha256"], "fit_count": len(fits),
                                           "runner_sha256": ref.provenance["runner_sha256"],
                                           "scored": {task: len(scores[task]) for task in tasks}})
