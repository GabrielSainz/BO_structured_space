#!/usr/bin/env python3
"""Compare I-first and C-first at the same archived AFGG stall."""

import argparse
import os
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
CASES = tuple((task, seed) for task in ("drd2_docking", "scaffold_hop") for seed in range(1, 6))


def cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "case", "summarize"))
    parser.add_argument("--input-root", required=True, type=Path, help="trusted results-replay root or a JSON manifest map")
    parser.add_argument("--output-root", required=True, type=Path, help="new release's results directory")
    parser.add_argument("--selector", default="replay:20261205")
    parser.add_argument("--history-root", type=Path, help="relocation of the hash-matched native ordered histories")
    parser.add_argument("--steps-per-arm", type=int, choices=(50,), default=50)
    parser.add_argument("--bank-size", type=int, choices=(80,), default=80)
    parser.add_argument("--case-index", type=int, choices=range(len(CASES)))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-after-depth", type=int, choices=range(1, 51), help="pause a real case at this depth in both arms")
    parser.add_argument("--verify-only", action="store_true", help="restore regional native state with zero generation or calls")
    args = parser.parse_args(argv)
    if args.stage == "case" and args.case_index is None:
        parser.error("case requires --case-index")
    if args.stage != "case" and (args.case_index is not None or args.resume or args.stop_after_depth or args.verify_only):
        parser.error("case-only options require the case stage")
    args.input_root, args.output_root = args.input_root.resolve(), args.output_root.resolve()
    if args.output_root.is_relative_to(args.input_root) or args.output_root.is_relative_to(HERE):
        parser.error("output must be a separate results directory")
    return args


def configure_imports():
    pilot = Path(os.environ.get("ANCHOR_REGION_CODE", HERE.parent / "afgg_region_pilot"))
    if (pilot / "pilot_data.py").is_file():
        sys.path.insert(0, str(pilot))


def inventory(args):
    from pilot_data import csv_rows, digest_json, io_path, read_json, sha, write_json
    from anchor_archive import ARMS, ORIGINAL_COUNTS, read_case, require
    from anchor_scores import archive_labels, score_key
    from anchor_summary import as_csv, shard_path

    inventory_rows, archive_scores = [], {}
    output = args.output_root
    for index, (task, seed) in enumerate(CASES):
        item = {"case_index": index, "task": task, "seed": seed, "planned": index < 8, "eligible": False,
                "status": "unavailable", "reason": None, "selector": args.selector,
                "expected_original_bank_size": ORIGINAL_COUNTS[index]}
        try:
            case = read_case(args.input_root, args.selector, task, seed, args.history_root, output)
            capture, first, bank = case["capture"], case["first"], case["bank"]
            size = len(case["rows"])
            folder = shard_path(output, item)
            freeze = {"first": first, "source_counts": case["source_counts"], "original_bank_key": bank["bank_key"],
                      "archive_hashes_before_labels": case["hashes"], "tie_break": "first in original clean bank order"}
            freeze_path = folder / "first_choices.json"
            if io_path(freeze_path).is_file():
                require(read_json(freeze_path) == freeze, "Frozen first choices differ from release inventory")
            else:
                write_json(freeze_path, freeze)
            item.update(manifest=case["manifest"], checkpoint_evaluation=capture["checkpoint_evaluation"],
                        checkpoint_best=capture["b_t"], stall_incumbent=capture["stall_incumbent_identity"],
                        capture_kind=capture["replay_kind"], native_history=case["history"], hashes=case["hashes"],
                        original_bank_key=bank["bank_key"], source_counts=case["source_counts"], original_bank_size=size,
                        incumbent_source=capture["I"], challenger_source=capture["C"],
                        I_nominee=first["I"]["canonical"] if first["I"] else None,
                        C_nominee=first["C"]["canonical"] if first["C"] else None,
                        identical_first_choice=first["I"]["canonical"] == first["C"]["canonical"] if all(first.values()) else None,
                        regional_pilot_flag=bank["branch_unavailable_reason"], first_choices_sha256=sha(freeze_path))
            provenance, labels, label_sha = archive_labels(case)
            item.update(verified_original_labels=len(labels), oracle_provenance=provenance,
                        original_bank_max=max(labels.values()) if labels else None,
                        original_bank_gain_ceiling=max(0., max(labels.values()) - capture["b_t"]) if labels else None)
            item["hashes"] = {**case["hashes"], "labels": label_sha}
            additions = {score_key(provenance, canonical): score for canonical, score in labels.items()}
            require(all(archive_scores.get(key, score) == score for key, score in additions.items()),
                    "Exact oracle versions have conflicting archived labels for a canonical identity")
            archive_scores.update(additions)
            require(size == ORIGINAL_COUNTS[index], f"Original bank count mismatch: {size}, expected {ORIGINAL_COUNTS[index]}")
            if not capture["C"] and not item["planned"] and capture["center_reason"] == "no_distinct_live_challenger":
                item.update(status="planned_exclusion", reason=capture["center_reason"])
            elif any(not capture[arm] for arm in ARMS):
                item["reason"] = capture["center_reason"]
            elif any(not first[arm] for arm in ARMS):
                item["reason"] = "no_rankable_source_nominee_" + "_".join(arm for arm in ARMS if not first[arm])
            else:
                require(item["planned"], "An expected no-challenger checkpoint has a distinct challenger")
                item.update(eligible=True, status="eligible", added_entries_planned=args.bank_size - size)
        except Exception as exc:
            item["reason"] = f"{type(exc).__name__}: {exc}"
        inventory_rows.append(item)
        print(f"{index} {task} seed {seed}: {item['status']} {item['reason'] or ''}")

    implementation = {path.name: sha(path) for path in sorted(HERE.glob("*.py")) if not path.name.startswith("test_")}
    design = {"selector": args.selector, "steps_per_arm": args.steps_per_arm, "bank_size": args.bank_size,
              "policy": "archived_master_source_then_native_LogEI", "policy_files_sha256": implementation,
              "candidate_universes": {"first": "original_clean_master_bank_source_contributors_only",
                                      "later": "shared_locked_80_molecule_bank_minus_own_assays"},
              "inventory": inventory_rows, "archived_scores_key": digest_json(archive_scores)}
    release = {**design, "release_key": digest_json(design)}
    release_path = output / "release.json"
    if io_path(release_path).is_file():
        require(read_json(release_path) == release, "Inventory changed. Use a fresh release for different archive or code")
    write_json(output / "private" / "archived_scores.json", archive_scores)
    write_json(release_path, release)
    csv_rows(output / "inventory.csv", as_csv(inventory_rows))
    return 2 if any(row["status"] == "unavailable" for row in inventory_rows) else 0


def run_case(args, release):
    from pilot_data import digest_json, io_path, read_json, sha, write_json, writer_lock
    from anchor_archive import ARMS, read_case, require
    from anchor_bank import build_bank
    from anchor_native import NativeReplay
    from anchor_paths import replay
    from anchor_scores import ScoreCache
    from anchor_summary import optional_json, shard_path

    index = args.case_index
    item = release["inventory"][index]
    if not item["eligible"]:
        print(f"Case {index}: {item['status']} ({item['reason']})")
        return 0 if item["status"] == "planned_exclusion" else 2
    task, seed = CASES[index]
    folder = shard_path(args.output_root, item)
    with writer_lock(folder):
        case = read_case(args.input_root, args.selector, task, seed, args.history_root, args.output_root)
        label_sha = sha(case["folder"] / "private_labels.json")
        require({**case["hashes"], "labels": label_sha} == item["hashes"], "Case input hashes differ from inventory")
        require(sha(folder / "first_choices.json") == item["first_choices_sha256"], "Frozen first choices changed")
        first = read_json(folder / "first_choices.json")["first"]
        require(first == case["first"], "Recomputed nominees disagree with frozen first choices")
        path = folder / "progress.json"
        progress = optional_json(path, None)
        if progress:
            require(progress["release_key"] == release["release_key"] and progress["input_hashes"] == item["hashes"],
                    "Shard belongs to a different release or inputs")
            require(args.resume or args.verify_only, "Existing shard requires --resume")
            if progress["status"] == "complete" and not args.verify_only:
                bank, _ = build_bank(case, folder, progress["input_key"], None)
                require(bank["bank_key"] == progress["bank_key"], "Completed shard's bank hash has changed")
                print(f"Case {index}: already complete")
                return 0
        if args.verify_only:
            native = NativeReplay(case, args.device)
            write_json(folder / "native_verification.json", {"device": args.device, "runtime": native.configuration,
                       "archive_runtime_differences": native.differences, "source_latent_readouts": native.source_readouts,
                       "input_hashes": item["hashes"],
                       "generation_attempts": 0, "fresh_oracle_attempts": 0, "gp_fits": 0})
            print(f"Case {index}: native checkpoint and original bank verified on {args.device}")
            return 0

        prior = progress
        if not progress:
            progress = {"release_key": release["release_key"], "input_hashes": item["hashes"], "bank_key": None,
                        "paths": {arm: [] for arm in ARMS}, "fits": [], "pending": None, "sessions": []}
        active = {"started_unix": time.time(), "last_update_unix": time.time(), "slurm": {
            k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT")
            if k in os.environ}}
        # A previous attempt can fail before native initialization. It has no
        # results or fitted configuration to bind to a different retry runtime.
        if not prior:
            progress.update(settings={}, input_key=digest_json({}))
        progress["sessions"].append(active)

        def save():
            active["last_update_unix"] = time.time()
            write_json(path, progress)

        progress.update(status="running", reason=None)
        save()
        try:
            import pilot_runtime as runtime

            provenance = item["oracle_provenance"]
            require(runtime.oracle_provenance(task) == provenance, "Active PMO oracle provenance differs from verified archive")
            native = NativeReplay(case, args.device)
            settings = {"release_key": release["release_key"], "input_hashes": item["hashes"], "runtime": native.configuration,
                        "runtime_differences": native.differences, "native_code_hashes": native.code_hashes, "oracle": provenance,
                        "device_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "SLURM_CPUS_PER_TASK")}}
            input_key = digest_json(settings)
            require(not progress["settings"] or progress["input_key"] == input_key, "Cannot resume with different native/runtime settings")
            progress.update(input_key=input_key, settings=settings, source_latent_readouts=native.source_readouts)
            save()
            bank, x = build_bank(case, folder, input_key, native.draw)
            require(progress["bank_key"] in (None, bank["bank_key"]), "Expanded bank changed on resume")
            progress["bank_key"] = bank["bank_key"]
            save()
            require(bank["status"] == "locked", f"{bank['status']}: {len(bank['content']['rows'])} of {args.bank_size} unique entries")
            original_scores = read_json(args.output_root / "private" / "archived_scores.json")
            require(digest_json(original_scores) == release["archived_scores_key"], "Archived score cache checksum differs")
            oracle = None

            def score_one(raw):
                nonlocal oracle
                with runtime.preserve_rng_state():
                    if oracle is None:
                        oracle = runtime.new_oracle(task, args.bank_size)
                    return runtime.scalar_oracle(oracle, raw)

            cache = ScoreCache(args.output_root / "private" / "fresh_scores.json", original_scores, provenance, score_one)
            for trace in progress["paths"].values():
                if not trace:
                    best = case["capture"]["b_t"]
                    trace.append({"depth": 0, "pre_best": best, "best": best, "gain": 0.})
            save()
            stop = args.stop_after_depth or args.steps_per_arm
            replay(progress, bank["content"]["rows"], first, native.predictor(x),
                   lambda row, receipt: cache.reveal(row, receipt, index), save, stop)
            complete = all(len(trace) == args.steps_per_arm + 1 for trace in progress["paths"].values())
            progress.update(status="complete" if complete else "paused", reason=None if complete else "requested_depth_pause")
            print(f"Case {index}: {progress['status']} at depth {stop}")
            return 0 if complete else 2
        except Exception as exc:
            progress.update(status="incomplete", reason=f"{type(exc).__name__}: {exc}")
            print(f"Case {index}: {progress['reason']}", file=sys.stderr)
            return 2
        finally:
            active["ended_unix"] = time.time()
            active["status"] = progress["status"]
            save()


def main(argv=None):
    args = cli(argv)
    configure_imports()
    from pilot_data import digest_json, read_json, sha, writer_lock
    from anchor_archive import require
    from anchor_summary import summarize

    output = args.output_root
    try:
        if args.stage == "inventory":
            with writer_lock(output):
                return inventory(args)
        release = read_json(output / "release.json")
        require(release["release_key"] == digest_json({k: v for k, v in release.items() if k != "release_key"}),
                "Release inventory checksum differs")
        require((args.selector, args.bank_size, args.steps_per_arm) ==
                (release["selector"], release["bank_size"], release["steps_per_arm"]), "CLI settings differ from release")
        require(all(sha(HERE / name) == checksum for name, checksum in release["policy_files_sha256"].items()),
                "Replay implementation changed since inventory")
        if args.stage == "case":
            return run_case(args, release)
        with writer_lock(output):
            return summarize(output, release)
    except Exception as exc:
        print(f"{args.stage}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
