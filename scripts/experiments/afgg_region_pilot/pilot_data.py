"""Artifact I/O and the prefix-only chemical definitions used by the pilot."""

import csv
import hashlib
import io
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
import selfies
from hdbo_benchmark.evaluation.cowboys_analysis import chemistry, load_run
from hdbo_benchmark.evaluation.cowboys_artifacts import load_molecular_checkpoint
from hdbo_benchmark.evaluation.metric_io import digest_json, io_path, read_json, write_json
from hdbo_benchmark.evaluation.stall_analysis import LOOKBACK, MIN_ASSAYS, first_stall, similarity
from hdbo_benchmark.evaluation.molecular_metrics import FINGERPRINT

TASKS = ("drd2_docking", "scaffold_hop")
SEEDS = tuple(range(1, 6))
ARCHIVE = Path("results/afgg_seqflow/hendrix-8701-snapshot-20261204-085823")
SOLVER = "afgg_seqflow"


def sha(path):
    value = hashlib.sha256()
    with io_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


@contextmanager
def atomic_file(path, mode):
    path = io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        kwargs = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
        with temporary.open(mode, **kwargs) as stream:
            yield stream
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def writer_lock(folder):
    """Use an OS lock that is released even when a Slurm job is killed."""
    folder = io_path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def csv_rows(path, rows, columns=()):
    keys = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with atomic_file(path, "w") as stream:
        output = csv.DictWriter(stream, fieldnames=keys)
        output.writeheader()
        output.writerows(rows)


def archived(root, task, seed):
    if root is None or not root.is_dir():
        return None
    status_path = root / f"{SOLVER}_{task}_{seed}_status.json"
    if not io_path(status_path).is_file():
        return None
    return load_molecular_checkpoint(status_path, solver=SOLVER)


def chemical(smiles):
    return chemistry(smiles, smiles_input=True)[:2]


def raw_decode(structure):
    return selfies.decoder(structure)


def prefix_context(structures, scores, t, incumbent_fp=None):
    if t is None:
        return {"checkpoint_evaluation": None, "reason": "no_first_stall"}
    first = int(np.argmax(scores[:t]))
    key, report_fp, _ = chemistry(structures[first])
    fp = incumbent_fp if incumbent_fp is not None else report_fp
    near = [similarity(chemistry(s)[1], fp) for s in structures[t - LOOKBACK:t]]
    numerator = sum(x is not None and x >= .50 for x in near)
    denominator = sum(x is not None for x in near)
    fraction = numerator / denominator if denominator else None
    best = float(scores[first])
    return {"checkpoint_evaluation": t, "b_t": best, "stall_incumbent_identity": key,
            "stall_incumbent_evaluation": first + 1, "near_count": numerator,
            "comparable_count": denominator, "near_fraction": fraction, "headroom": 1 - best,
            "low_contact": fraction is not None and fraction <= .25 and best <= .95,
            "membership_fingerprint": FINGERPRINT}


def inventory(root, task, seed):
    base = {"task": task, "seed": seed, "oracle_calls": 0}
    raw = archived(root, task, seed)
    if raw is None or raw["structures"] is None:
        export = export_target(root, task, seed)
        return {**base, "status": "archive_unavailable", "export_target": export,
                "checkpoint_evaluation": export["checkpoint_evaluation"] if export else None,
                "reason": "full_ordered_history_unavailable"}
    if (raw["status"]["function_name"], raw["status"]["seed"]) != (task, seed):
        raise ValueError("Archive task/seed disagrees with its filename")
    scores, structures = raw["scores"], raw["structures"]
    if not scores or not np.isfinite(scores).all():
        raise ValueError("Archived score history is empty or nonfinite")
    t = first_stall(np.maximum.accumulate(scores), MIN_ASSAYS)
    report = {**base, **prefix_context(structures, scores, t), "status": "inventoried",
              "sources": raw["sources"], "warnings": raw["warnings"],
              "provenance": raw["status"].get("solver_configuration", {})}
    if t is None:
        return report
    n_initial = raw["status"]["initial_history_size"]
    doc = raw["iterations"]
    if not doc or t >= len(scores) or t - n_initial >= len(doc["iterations"]):
        return {**report, "native_audit": {"reason": "first_post_checkpoint_sidecar_unavailable"}}
    # Reuse the repository’s chronological and pre-oracle validation when the sidecars exist.
    status_path = root / f"{SOLVER}_{task}_{seed}_status.json"
    checked = load_run(status_path, 300, solver=SOLVER)
    if checked["errors"]:
        raise ValueError(f"Unaligned archived artifacts: {checked['errors']}")
    step = t - n_initial + 1
    decision = doc["iterations"][step - 1]
    preds = (raw["predictions"] or {}).get("predictions", [])
    prediction = next((p for p in preds if p["bo_step"] == step), None)
    _, incumbent_fp = chemical(report["stall_incumbent_identity"])
    selected = decision["selected_smiles"][0]
    selected_key, selected_fp = chemical(selected)
    candidates = decision.get("top_candidate_diagnostics", decision.get("top_candidates"))
    ranked = []
    for row in candidates or []:
        key, fp = chemical(row.get("canonical_smiles"))
        if row.get("structure") is not None:
            structure_key, structure_fp, _ = chemistry(row["structure"])
            if structure_key == key:
                fp = structure_fp
        sim = similarity(fp, incumbent_fp)
        ranked.append({**row, "canonical_smiles": key, "similarity_to_stall_incumbent": sim,
                       "source_slot": row.get("source_slot"), "chosen": key is not None and key == selected_key})
    near = [row for row in ranked if row["similarity_to_stall_incumbent"] is not None
            and row["similarity_to_stall_incumbent"] >= .50]
    selected_sim = similarity(selected_fp, incumbent_fp)
    cap = decision.get("top_k_candidate_diagnostics_limit")
    rankable = decision.get("available_unique_top_10_candidate_count")
    return {**report, "native_audit": {
        "bo_step": step, "evaluation": t + 1, "pre_evaluation_prediction": prediction,
        "selected_canonical": selected_key, "selected_similarity": selected_sim,
        "selected_source_slot": decision.get("selected_source_slot"),
        "raw_pool_size_configured": report["provenance"].get("pool_size"), "diagnostic_cap": cap,
        "ranked_count": len(ranked), "reported_rankable_count": rankable,
        "rankable_coverage": ("matches_reported_count" if candidates is not None and len(ranked) == rankable
                              else "unknown"),
        "raw_decode_coverage": "unknown", "raw_source_coverage": "unknown",
        "near_present": bool(near) if ranked and incumbent_fp is not None else None,
        "best_near_rank": min((r["rank"] for r in near), default=None),
        "near_chosen": selected_sim >= .50 if selected_sim is not None else None,
        "candidates": ranked}}


def export_target(root, task, seed):
    """An optional stall export can supply an index and earlier report identity only."""
    from zipfile import ZipFile
    targets = []
    if root is not None and root.is_file() and root.suffix.lower() == ".zip":
        with ZipFile(root) as archive:
            for name in archive.namelist():
                if name.endswith(".csv") and (Path(name).stem == task or "checkpoint" in Path(name).stem.lower()):
                    targets.extend(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
    elif root is not None and root.is_dir():
        for path in [*root.glob("*checkpoint*.csv"), root / "tables" / f"{task}.csv", root / f"{task}.csv"]:
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    targets.extend(csv.DictReader(stream))
    match = next((row for row in targets if row.get("task") == task and row.get("seed") == str(seed)), None)
    if match is None:
        return None
    return {"checkpoint_evaluation": int(match["checkpoint_evaluation"]) if match.get("checkpoint_evaluation") else None,
            "incumbent_evaluation": match.get("incumbent_evaluation"),
            "incumbent_smiles": match.get("incumbent_smiles"), "incumbent_score": match.get("incumbent_score")}


def membership(s_i, s_c, threshold=.50, *, valid=True):
    near_i = s_i >= threshold if s_i is not None else None
    near_c = s_c >= threshold if s_c is not None else None
    if not valid:
        destination = "invalid_fingerprint"
    elif s_i is None:
        destination = "incumbent_unavailable"
    elif s_c is None:
        destination = "I" if near_i else "outside_incumbent"
    elif not (near_i or near_c):
        destination = "outside_pair"
    else:
        destination = "I" if s_i >= s_c else "C"
    return {"s_I": s_i, "s_C": s_c, "near_I": near_i, "near_C": near_c, "destination": destination}


def centers(anchor_meta, best):
    possible = [a for a in anchor_meta if a["canonical"] is not None and a["latent_available"]]
    rank = lambda a: (-a["score"], a["evaluation"], a["canonical"], a["slot"])
    i = min((a for a in possible if a["score"] == best), key=rank, default=None)
    i_fp = chemical(i["canonical"])[1] if i else None
    for anchor in anchor_meta:
        anchor["similarity_to_I"] = similarity(i_fp, chemical(anchor["canonical"])[1])
    c = min((a for a in possible if i and a["canonical"] != i["canonical"]
             and a["similarity_to_I"] is not None and a["similarity_to_I"] <= .35),
            key=rank, default=None)
    reason = ("no_fingerprintable_live_best_with_latent" if i is None else
              "no_distinct_live_challenger" if c is None else None)
    return {"I": i, "C": c, "center_reason": reason, "live_anchors": anchor_meta}


def stable_seed(*parts):
    return int(digest_json(parts)[:8], 16)

