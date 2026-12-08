"""Expand a checkpoint once, in balanced blocks, without an evaluator."""

import time

import torch

from pilot_data import atomic_file, digest_json, io_path, read_json, sha, stable_seed, write_json

from anchor_archive import ARMS, BLOCK, EXTENSION_CAP, WEIGHT, require, tensor_file, tensor_ok


BANK_SIZE = 80


def extension_key(case):
    return [case["task"], case["seed"], case["capture"]["checkpoint_evaluation"],
            case["hashes"]["snapshot"], case["diagnostic_seed"], "anchor_source_extension_v1"]


def merged_candidates(case, added):
    rows = {r["canonical"]: {**r, "sources": list(r["sources"]),
                             "contributing_draw_ids": list(r["contributing_draw_ids"])} for r in case["rows"]}
    novel = []
    prefix = set(case["capture"]["prefix_canonical"])
    for row in added:
        key = row["canonical"]
        if row["processor_substitution"] or not row["valid"] or key is None or row["seen"] or key in prefix:
            continue
        if key not in rows:
            rows[key] = {**row, "origin": "added", "sources": [], "contributing_draw_ids": []}
            novel.append(key)
        entry = rows[key]
        entry["sources"] = sorted(set(entry["sources"]) | {row["source_region"]})
        entry["contributing_draw_ids"].append(row["draw_id"])
    # Keep earlier blocks whole. Only the excess in the final eligible block
    # competes for admission, in a fixed pseudorandom order.
    novel.sort(key=lambda key: (rows[key]["block"], digest_json([extension_key(case), "block_order", key])))
    ordered = [rows[row["canonical"]] for row in case["rows"]] + [rows[key] for key in novel]
    return ordered[:BANK_SIZE]


def build_bank(case, folder, input_key, draw):
    metadata_path, tensor_path = folder / "expanded_bank.json", folder / "expanded_bank.pt"
    if io_path(metadata_path).is_file():
        bank = read_json(metadata_path)
        require(bank["input_key"] == input_key and digest_json(bank["content"]) == bank["bank_key"],
                "Expanded bank metadata belongs to different inputs or has changed")
        require(sha(tensor_path) == bank["content"]["features_sha256"], "Expanded bank feature digest differs")
        return bank, tensor_file(tensor_path)["features"]

    journal_path = folder / "generation.json"
    journal = read_json(journal_path) if io_path(journal_path).is_file() else {"input_key": input_key, "attempts": []}
    require(journal["input_key"] == input_key, "Extension progress belongs to different inputs")
    attempts = journal["attempts"]
    raw = case["bank"]["raw"]
    seeds = {row["stream_seed"] for row in raw}
    key = extension_key(case)
    plan = []
    for offset in range(0, EXTENSION_CAP, BLOCK):
        for source in ARMS:
            for position in range(offset + 1, offset + BLOCK + 1):
                stream = stable_seed(*key, source, case["capture"][source]["anchor_id"], position)
                require(stream not in seeds, "Extension RNG stream collides with an original or extension stream")
                seeds.add(stream)
                plan.append({"source": source, "position": position, "draw_id": len(raw) + len(plan),
                             "stream": stream, "block": offset // BLOCK + 1})
    require(len(attempts) <= len(plan), "Extension attempt cap exceeded")
    added, features = [], {}
    for i, spec in enumerate(plan):
        if i >= len(attempts) and i % (BLOCK * len(ARMS)) == 0 and len(merged_candidates(case, added)) == BANK_SIZE:
            break
        draw_id = spec["draw_id"]
        path = folder / "draws" / f"{draw_id}.pt"
        if i == len(attempts):
            entry = {**spec, "status": "reserved", "started_unix": time.time()}
            attempts.append(entry)
            write_json(journal_path, journal)
            try:
                row, tensors, work = draw(spec["source"], spec["position"], draw_id, spec["stream"])
                with atomic_file(path, "wb") as stream:
                    torch.save({"row": row, "work": work, **tensors}, stream)
            except Exception as exc:
                entry.update(status="failed", error=f"{type(exc).__name__}: {exc}", ended_unix=time.time())
                write_json(journal_path, journal)
                raise
        else:
            entry = attempts[i]
            require(all(entry[k] == v for k, v in spec.items()), "Extension draw plan changed on resume")
        status = entry["status"]
        if status == "reserved" and not io_path(path).is_file():
            entry.update(status="ambiguous", error="Process ended before saving a durable generated draw")
            write_json(journal_path, journal)
            continue
        if status in ("failed", "ambiguous"):
            continue
        checksum = sha(path)
        require(status == "reserved" or (status == "generated" and entry["tensor_sha256"] == checksum),
                "Extension draw receipt has changed")
        payload = tensor_file(path)
        row = payload["row"]
        require((row["draw_id"], row["source_region"], row["stream_seed"], row["position_within_source"])
                == (draw_id, spec["source"], spec["stream"], spec["position"])
                and row["source_anchor_id"] == case["capture"][spec["source"]]["anchor_id"]
                and row["weight"] == WEIGHT and tensor_ok(payload["features"], (1, 2048), torch.float64)
                and tensor_ok(payload["latents"], (1, *case["tensors"]["latents"].shape[1:]), torch.float32),
                "Extension receipt has invalid source, settings or feature/latent mapping")
        if status == "reserved":
            entry.update(status="generated", tensor_sha256=checksum, ended_unix=time.time(), work=payload["work"])
            write_json(journal_path, journal)
        added.append({**row, "block": spec["block"], "draw_tensor_sha256": checksum})
        features[draw_id] = payload["features"]

    rows = merged_candidates(case, added)
    blocks = len(attempts) // (BLOCK * len(ARMS))
    x = [case["tensors"]["features"]]
    for i, row in enumerate(rows):
        row["bank_index"] = i
        if row["origin"] == "added":
            row["feature_index"] = x[0].shape[0] + len(x) - 1
            x.append(features[row["draw_id"]])
    x = torch.cat(x)
    with atomic_file(tensor_path, "wb") as stream:
        torch.save({"features": x}, stream)
    content = {"rows": rows, "extension_raw": added, "completed_blocks": blocks,
               "features_sha256": sha(tensor_path), "generation_sha256": sha(journal_path),
               "original_bank_key": case["bank"]["bank_key"], "input_key": input_key,
               "target_size": BANK_SIZE, "weight": WEIGHT, "block_per_source": BLOCK,
               "raw_attempt_cap_per_source": EXTENSION_CAP, "extension_key": key}
    bank = {"input_key": input_key, "bank_key": digest_json(content), "content": content,
            "status": "locked" if len(rows) == BANK_SIZE else "extension_cap_short_bank"}
    write_json(metadata_path, bank)
    return bank, x
