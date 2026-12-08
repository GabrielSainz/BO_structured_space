"""Verify the capture and freeze source nominees before reading endpoint labels."""

from collections import Counter
from pathlib import Path, PurePosixPath
from math import isfinite
from re import fullmatch

import numpy as np
import torch

from pilot_analysis import best_candidate, clean_bank
from pilot_data import (
    ARCHIVE, SOLVER, archived, centers, chemical, digest_json, io_path, prefix_context,
    raw_decode, read_json, sha, stable_seed,
)
from hdbo_benchmark.evaluation.stall_analysis import MIN_ASSAYS, first_stall


ARMS = ("I", "C")
ORIGINAL_COUNTS = (39, 38, 37, 39, 40, 40, 40, 40, 19, 20)
WEIGHT, BLOCK, EXTENSION_CAP = .95, 10, 80


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest_path(root, task, seed):
    if io_path(root).is_dir():
        return root / task / f"seed-{seed}" / "manifest.json"
    mapping = read_json(root)
    require(mapping.get("schema") == 1, "Unsupported manifest map schema")
    key = f"{task}/{seed}"
    require(key in mapping["manifests"], f"Manifest map has no entry for {key}")
    return (root.parent / mapping["manifests"][key]).resolve()


def load_snapshot(path):
    # Regional snapshots also contain unused Python/NumPy RNG state. Allow only
    # the NumPy types needed by that state in the restricted weights-only loader.
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(allowed), io_path(path).open("rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=True)


def tensor_file(path):
    with io_path(path).open("rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=True)


def tensor_ok(tensor, shape, dtype):
    return (isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == shape
            and tensor.dtype == dtype and bool(tensor.isfinite().all()))


def check_history(settings, task, seed, capture, state, history_root):
    sources = settings["archive_sources"]
    recorded = {PurePosixPath(row["path"]).name: row["sha256"] for row in sources}
    base = f"{SOLVER}_{task}_{seed}"
    core = [base + suffix for suffix in ("_status.json", "_history.npz", "_iteration_results.json")]
    require(all(name in recorded for name in core), "Native ordered replay sidecars lack recorded hashes")
    candidates = [history_root] if history_root else [Path(settings["input_root"]), Path.cwd() / ARCHIVE]
    folder = next((p for p in candidates if all(io_path(p / name).is_file() for name in core)), None)
    require(folder is not None, "Missing native status, history or iteration sidecar (see --history-root)")
    verified = [name for name in recorded if io_path(folder / name).is_file()]
    for name in verified:
        require(sha(folder / name) == recorded[name], f"Native sidecar hash mismatch: {name}")
    native = archived(folder, task, seed)
    status = native["status"]
    require((status["function_name"], status["seed"]) == (task, seed), "Native history task/seed mismatch")
    t, initial = capture["checkpoint_evaluation"], status["initial_history_size"]
    require(initial == capture["configuration"]["n_initial"] == 10, "Initial design size mismatch")
    for key, value in status["solver_configuration"].items():
        if key not in ("device", "gpu", "versions", "python", "cuda_version"):
            require(capture["configuration"].get(key) == value, f"Native configuration mismatch: {key}")
    require(native["scores"][:t] == state["scores"] and native["structures"][:t] == capture["prefix_selfies"],
            "Native ordered scores or SELFIES differ from capture")
    with np.load(io_path(folder / core[1]), allow_pickle=False) as history:
        require(np.array_equal(history["x"][:t], state["features"].numpy()), "Native prefix GP features differ")
    decisions = native["iterations"]["iterations"][:t - initial]
    require(len(decisions) == t - initial, "Native selected proposal sidecar ends before the stall")
    for j, decision in enumerate(decisions, initial):
        structure = capture["prefix_selfies"][j]
        require(decision["selected_decoded_structures"] == [structure], "Native ordered proposal SELFIES differ")
        oracle_input = decision.get("selected_raw_smiles")
        if isinstance(oracle_input, list):
            oracle_input, = oracle_input
        require(capture["prefix_raw"][j] == (oracle_input or raw_decode(structure)), "Native ordered oracle inputs differ")
    return {"verified": verified, "missing_optional": sorted(recorded.keys() - set(verified)), "root": str(folder)}


def check_capture(capture, state, settings, task, seed, history_root):
    config = capture["configuration"]
    require(digest_json(config) == capture["configuration_sha256"], "Capture configuration digest mismatch")
    require(all(config.get(k) == v for k, v in settings["runtime"].items()), "Manifest runtime differs from capture")
    required = {"implementation": "afgg_seqflow_reference_sequential_v1", "batch_size": 1,
                "gp_observations": "actual_evaluated_structures", "selection_acquisition": "LogExpectedImprovement",
                "gp_noise_floor": 1e-4, "bridge_levels": 11, "pool_size": BLOCK, "anchor_weight": WEIGHT}
    require(all(config.get(k) == v for k, v in required.items()), "Missing or incompatible native replay settings")
    t, scores = capture["checkpoint_evaluation"], state["scores"]
    require(len(scores) == t == capture["cached_archive_scores"] and all(isfinite(x) for x in scores),
            "Capture lacks a verified archive score for every prefix observation")
    require(capture["replay_kind"] in ("faithful_replay", "exact_prefix_with_platform_differences")
            and capture["prospective_prefix_attempts"] == 0, "Capture is not a verified historical replay")
    require(tensor_ok(state["features"], (t, 2048), torch.float64) and state["gp_state"], "Invalid frozen GP tensors")
    require(first_stall(np.maximum.accumulate(scores), MIN_ASSAYS) == t, "Snapshot does not end at the first stall")
    require(capture["next_bo_step"] == t - config["n_initial"] + 1, "Next native BO step disagrees with prefix")
    require(len(capture["prefix_selfies"]) == len(capture["prefix_raw"]) == t, "Incomplete ordered prefix")
    require([chemical(raw)[0] for raw in capture["prefix_raw"]] == capture["prefix_canonical"], "Prefix identities differ")
    require(set(state["seen"]) == set(capture["prefix_raw"]), "Snapshot seen set differs from observed inputs")
    ctx = prefix_context(capture["prefix_selfies"], scores, t)
    for field in ("b_t", "stall_incumbent_identity", "stall_incumbent_evaluation", "membership_fingerprint"):
        require(ctx[field] == capture[field], f"First-stall {field} differs from snapshot")
    anchors = capture["live_anchors"]
    latent_shape = (config["sequence_length"], 40)  # Saved NFBO GuacaMol vocabulary width.
    for slot, (anchor, latent) in enumerate(zip(anchors, state["latents"], strict=True)):
        j = anchor["evaluation"] - 1
        key = anchor["canonical"]
        require(0 <= j < t and anchor["slot"] == slot and anchor["score"] == scores[j]
                and anchor["raw"] == capture["prefix_raw"][j] and key == capture["prefix_canonical"][j]
                and anchor["anchor_id"] == digest_json([task, seed, t, key, j + 1])[:20],
                f"Live anchor {slot} disagrees with its ordered observation")
        require(anchor["latent_available"] and tensor_ok(latent, latent_shape, torch.float32),
                f"Missing or invalid saved latent for live anchor {slot}")
    selected = centers([dict(a) for a in anchors], max(scores))
    require(all(capture[k] == v for k, v in selected.items()), "Archived center selection disagrees with regional chooser")
    return check_history(settings, task, seed, capture, state, history_root)


def nominations_by_source(rows, raw):
    by_id = {row["draw_id"]: row for row in raw}
    result, counts = {}, {}
    for source in ARMS:
        eligible = [row for row in rows if source in row["sources"]]
        ranked = [(row, best_candidate([row])[1]) for row in eligible]
        ranked = [(row, value) for row, value in ranked if value is not None]
        winner, value = best_candidate(eligible)
        ties = [row["draw_id"] for row, score in ranked if score == value]
        counts[source] = {"raw": sum(row["source_region"] == source for row in raw),
                          "clean": len(eligible), "rankable": len(ranked)}
        result[source] = None if winner is None else {
            **winner, "nominating_source": source, "representative_draw_id": winner["draw_id"],
            "source_draw_ids": [i for i in winner["contributing_draw_ids"] if by_id[i]["source_region"] == source],
            "tied_representative_draw_ids": ties,
        }
    return result, counts


def candidate_rows(clean, raw):
    by_id = {row["draw_id"]: row for row in raw}
    return [{**row, "origin": "original", "bank_index": i, "feature_index": row["draw_id"],
             "sources": sorted({by_id[j]["source_region"] for j in row["contributing_draw_ids"]})}
            for i, row in enumerate(clean)]


def check_bank(bank, tensors, capture, task, seed, diagnostic_seed):
    raw = bank["raw"]
    config, t = capture["configuration"], capture["checkpoint_evaluation"]
    prefix = set(capture["prefix_canonical"])
    require(bank["status"] == "complete" and bank["endpoint_oracle_calls"] == 0, "Master bank was not frozen before scoring")
    require(bank["work"]["raw_endpoints"] == len(raw) and bank["work"]["oracle_calls"] == 0
            and bank["work"]["snis_samples_per_level"] == config["snis_samples"], "Master bank work disagrees with settings")
    require(tensor_ok(tensors["features"], (len(raw), 2048), torch.float64)
            and tensor_ok(tensors["latents"], (len(raw), config["sequence_length"], 40), torch.float32),
            "Original bank feature or latent rows are missing or misindexed")
    positions = Counter()
    for i, row in enumerate(raw):
        source = row["source_region"]
        require(source in ARMS and capture[source] is not None, "Raw draw has no live source")
        anchor = capture[source]
        positions[source] += 1
        replicate = (positions[source] - 1) // BLOCK
        stream = stable_seed(diagnostic_seed, task, seed, t, "master_bank", anchor["anchor_id"], replicate)
        require(row["draw_id"] == i and row["experiment"] == "master_bank" and row["weight"] == WEIGHT
                and row["bridge_steps"] == config["bridge_levels"] - 1 and row["replicate"] == replicate
                and row["stream_seed"] == stream and row["position_within_source"] == positions[source]
                and (row["source_anchor_id"], row["source_identity"], row["source_slot"])
                == (anchor["anchor_id"], anchor["canonical"], anchor["slot"]), "Original draw source or stream mismatch")
        key = row["canonical"]
        require(row["seen"] == (key is not None and key in prefix), "Original draw prefix exclusion disagrees with capture")
        if row["valid"]:
            require(key is not None and chemical(row["oracle_input"])[0] == key
                    and chemical(raw_decode(row["raw_selfies"]))[0] == key, "Original draw identity mismatch")
    require(all(positions[s] == (20 if capture[s] else 0) for s in ARMS), "Expected 20 master draws per live source")
    clean, losses = clean_bank(raw)
    require(clean == bank["clean"] and losses == bank["losses"] and digest_json(clean) == bank["bank_key"],
            "Original clean bank representatives, lineage or digest differ")
    return candidate_rows(clean, raw)


def read_case(root, selector, task, seed, history_root, output_root):
    match = fullmatch(r"replay:(\d+)", selector)
    require(match is not None, "Selector must be replay:<diagnostic seed>")
    diagnostic_seed = int(match[1])
    manifest = manifest_path(root, task, seed)
    doc = read_json(manifest)
    require(doc["schema"] == 1 and (doc["task"], doc["seed"]) == (task, seed), "Manifest task/seed or schema mismatch")
    entry = doc["runs"].get(selector)
    require(entry is not None, f"No manifest run for {selector}")
    settings = entry["settings"]
    require(settings["mode"] == "replay" and entry["capture"] == "captured",
            f"Checkpoint unavailable: {entry.get('capture_reason') or entry['capture']}")
    folder = (manifest.parent / entry["folder"]).resolve()
    require(folder.is_relative_to(manifest.parent.resolve()) and not output_root.is_relative_to(manifest.parent.resolve()),
            "Use a contained checkpoint folder and a separate output release")
    require(folder.name == digest_json(settings)[:24], "Manifest run folder disagrees with the settings digest")
    diag = folder / f"diagnostic-{diagnostic_seed}"
    files = {"manifest": manifest, "capture": folder / "capture.json", "snapshot": folder / "snapshot.pt",
             "bank": diag / "bank.json", "features": diag / "bank.pt"}
    hashes = {key: sha(path) for key, path in files.items()}
    capture, bank = read_json(files["capture"]), read_json(files["bank"])
    require(capture["status"] == "captured" and capture["mode"] == "replay", "Selected capture lacks native replay state")
    require(hashes["snapshot"] == capture["snapshot_sha256"] and hashes["features"] == bank["tensor_sha256"],
            "Archived snapshot or proposal tensor digest mismatch")
    state, tensors = load_snapshot(files["snapshot"]), tensor_file(files["features"])
    history = check_capture(capture, state, settings, task, seed, history_root)
    rows = check_bank(bank, tensors, capture, task, seed, diagnostic_seed)
    nominees, counts = nominations_by_source(rows, bank["raw"])
    return {"task": task, "seed": seed, "selector": selector, "diagnostic_seed": diagnostic_seed,
            "manifest": str(manifest), "folder": folder, "hashes": hashes, "history": history, "settings": settings,
            "capture": capture, "state": state, "bank": bank, "tensors": tensors, "rows": rows,
            "first": nominees, "source_counts": counts}
