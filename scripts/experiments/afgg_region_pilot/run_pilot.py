#!/usr/bin/env python3
"""Regional AFGG–SeqFlow pilot. Use only a pilot-owned output directory."""

import argparse
import os
import platform
import sys
import time
from itertools import product
from pathlib import Path

from pilot_data import (
    ARCHIVE, SEEDS, TASKS, archived, csv_rows, digest_json, inventory, read_json, sha,
    stable_seed, write_json, writer_lock,
)

STAGES = ("inventory", "capture", "locality", "propose", "label", "branches", "summarize")
HERE = Path(__file__).resolve().parent


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stages", nargs="+", choices=STAGES, metavar="STAGE",
                     help="ordered stages: " + ", ".join(STAGES))
    cli.add_argument("--input-root", type=Path, help="directory with native status/history sidecars, or a stall export ZIP")
    cli.add_argument("--output-root", type=Path, required=True, help="separate pilot-owned output directory")
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--capture-mode", choices=("replay", "prospective"), default="replay")
    cli.add_argument("--diagnostic-seed", type=int, default=20261205)
    cli.add_argument("--prefix-call-limit", type=int, default=0, help="hard cap per prospective campaign, including initialization")
    cli.add_argument("--label-attempt-limit", type=int, default=40, help="hard cap per checkpoint including failed attempts")
    cli.add_argument("--distinct-label-limit", type=int, default=40, help="hard cap on distinct attempted endpoints per checkpoint")
    cli.add_argument("--device", default=os.environ.get("HDBO_TORCH_DEVICE", "cpu"), help="native Torch device, e.g. cpu or cuda")
    cli.add_argument("--depth-ablation", action="store_true", help="run a separate 5-versus-10 full-grid locality comparison")
    return cli


def dependencies(args):
    import hdbo_benchmark
    source = Path(hdbo_benchmark.__file__).resolve().parent
    if args.input_root is None:
        candidates = [Path.cwd() / ARCHIVE, source.parents[1] / ARCHIVE]
        args.input_root = next((p for p in candidates if p.is_dir()), None)
    if args.input_root is not None:
        args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.input_root is not None and (args.output_root == args.input_root
                                       or args.output_root.is_relative_to(args.input_root)):
        raise ValueError("The output root must be separate from the input archive")
    if args.output_root.is_relative_to(HERE):
        raise ValueError("Keep generated outputs outside the pilot code directory")
    hashes = {str(p.name): sha(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")} | {
        str(p.relative_to(source)): sha(p) for p in (
            source / "solvers/afgg_seqflow.py", source / "experiments/run.py",
            source / "benchmarks/load_problems.py", source / "evaluation/stall_analysis.py",
            source / "evaluation/molecular_metrics.py", source / "utils/logging/candidate_diagnostics.py",
        )}
    return hashes, source.parents[1]


def capture_stage(args, task, seed, shard, hashes):
    from pilot_runtime import Divergence, asset_paths, capture, oracle_provenance, reference
    from poli.core.util.seeding import seed_python_numpy_and_torch

    report = inventory(args.input_root, task, seed) if args.capture_mode == "replay" else {}
    replay = args.capture_mode == "replay"
    raw = archived(args.input_root, task, seed) if replay else None
    if replay and (raw is None or raw["structures"] is None or raw["iterations"] is None):
        outcome = {"status": "unavailable", "reason": "missing_full_replay_archive",
                   "prefix_oracle_calls": 0, "archive_inventory": report}
        write_json(shard / "replay_unavailable.json", outcome)
        raise FileNotFoundError("Replay requires the full ordered archive and selected-row sidecar")
    if replay and report["checkpoint_evaluation"] is None:
        settings = {"mode": "replay", "sources": raw["sources"], "code_hashes": hashes}
        folder = shard / "runs" / digest_json(settings)[:24]
        result = {"status": "unavailable", "reason": "no_first_stall", "cached_archive_scores": 0}
        write_json(folder / "capture.json", result)
        return folder, result, settings, None
    root, nfbo, checkpoint = asset_paths()
    seed_python_numpy_and_torch(seed)  # Native runner seeds before creating SeqFlow.
    ref = reference(args.device)
    settings = {"mode": args.capture_mode, "runtime": ref.provenance, "code_hashes": hashes,
                "reference_root": str(root), "nfbo_root": str(nfbo), "checkpoint_path": str(checkpoint),
                "input_root": str(args.input_root) if args.input_root else None,
                "archive_sources": raw["sources"] if replay else None,
                "prospective_oracle": oracle_provenance(task) if not replay else None,
                "prefix_cap": args.prefix_call_limit if not replay else 0}
    folder = shard / "runs" / digest_json(settings)[:24]
    result_path = folder / "capture.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["status"] == "captured" and sha(folder / "snapshot.pt") != result["snapshot_sha256"]:
            raise ValueError("Cached capture failed snapshot checksum verification")
        return folder, result, settings, ref
    try:
        result = capture(args, task, seed, folder, raw, report, ref)
    except Divergence as exc:
        result = {"status": "unavailable", "reason": "replay_divergence" if replay else "prospective_retry_divergence",
                  "divergence": exc.details, "checkpoint_evaluation": report.get("checkpoint_evaluation"),
                  "cached_archive_scores": exc.details.get("cached_prefix_scores_released", 0)}
        if not replay:
            write_json(result_path, result)
            raise
    write_json(result_path, result)
    return folder, result, settings, ref


def stage_output(shard, keyed, filename, rows, columns):
    csv_rows(keyed / filename, rows, columns)
    csv_rows(shard / filename, rows, columns)


def run_shard(args, task, seed, stages, hashes):
    shard = args.output_root / task / f"seed-{seed}"
    manifest_path = shard / "manifest.json"
    selector = f"{args.capture_mode}:{args.diagnostic_seed}"
    job = {key: os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
           "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT", "SLURM_CPUS_PER_TASK")}
    job.update(python=sys.version.split()[0], host_platform=platform.platform(), time_unix=time.time(),
               mode=args.capture_mode, diagnostic_seed=args.diagnostic_seed,
               input_root=str(args.input_root) if args.input_root else None, output_root=str(args.output_root),
               code_path=str(HERE), original_package_path=str(Path(sys.modules["hdbo_benchmark"].__file__).resolve().parent),
               device=args.device, prefix_limit=args.prefix_call_limit,
               label_attempt_limit=args.label_attempt_limit, distinct_label_limit=args.distinct_label_limit)
    with writer_lock(shard):
        manifest = read_json(manifest_path) if manifest_path.exists() else {
            "schema": 1, "task": task, "seed": seed, "runs": {}, "attempts": []}
        manifest["attempts"].append(job)
        write_json(manifest_path, manifest)
        ref, restored = None, None
        for stage in stages:
            try:
                if stage == "inventory":
                    info = inventory(args.input_root, task, seed)
                    write_json(shard / "inventory.json", info)
                    manifest["inventory"] = {"status": info["status"], "t": info.get("checkpoint_evaluation")}
                    print(f"{task} seed {seed} inventory: {info['status']} t={info.get('checkpoint_evaluation')}", flush=True)
                    continue
                if stage == "capture":
                    folder, result, settings, ref = capture_stage(args, task, seed, shard, hashes)
                    restored = None
                    old = manifest["runs"].get(selector, {})
                    if old.get("folder") != folder.relative_to(shard).as_posix():
                        old = {}
                    entry = {**old, "folder": folder.relative_to(shard).as_posix(),
                             "capture": result["status"], "capture_reason": result.get("reason"),
                             "settings": settings}
                    manifest["runs"][selector] = entry
                    print(f"{task} seed {seed} capture: {result['status']} {result.get('reason') or ''} "
                          f"t={result.get('checkpoint_evaluation')} {result.get('divergence', '')}", flush=True)
                    continue
                if selector not in manifest["runs"]:
                    raise FileNotFoundError("Run capture for this mode and diagnostic seed before dependent stages")
                entry = manifest["runs"][selector]
                if entry["settings"]["code_hashes"] != hashes:
                    raise ValueError("Implementation hashes changed. Run capture to resolve a new configuration key.")
                folder = shard / entry["folder"]
                report = read_json(folder / "capture.json")
                diag = folder / f"diagnostic-{args.diagnostic_seed}"
                if report["status"] != "captured":
                    message = {"status": "unavailable", "reason": report.get("reason"), "oracle_calls": 0}
                    write_json(diag / f"{stage}.json", message)
                    if stage in ("locality", "branches"):
                        filename = "locality.csv" if stage == "locality" else "branch_trace.csv"
                        rows = [{"task": task, "seed": seed, "status": "unavailable", "reason": report.get("reason")}]
                        stage_output(shard, diag, filename, rows, ("task", "seed", "status", "reason"))
                    entry[stage] = message["status"]
                    print(f"{task} seed {seed} {stage}: {message['reason']}", flush=True)
                    continue

                def state():
                    nonlocal ref, restored
                    from pilot_runtime import reference, restore
                    if restored is None:
                        if ref is None:
                            ref = reference(args.device)
                        if ref.provenance != entry["settings"]["runtime"]:
                            raise ValueError("Reference assets/software/device differ from the captured runtime")
                        restored = restore(folder, report, ref)
                    return restored

                status = run_stage(stage, args, task, seed, shard, folder, diag, report, state)
                entry[stage] = status
                print(f"{task} seed {seed} {stage}: {status}", flush=True)
            except Exception as exc:
                job.update(failed_stage=stage, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                write_json(manifest_path, manifest)


def run_stage(stage, args, task, seed, shard, folder, diag, report, state):
    from pilot_analysis import (
        POLICIES, availability, branch_paths, clean_bank, comparisons, locality_yields,
        nominations, proposal_audit, ranking_results, save_labels, sealed_revealer,
    )

    if stage == "locality":
        from pilot_runtime import direct_decode, draw_batches, preserve_rng_state
        path = diag / ("depth.json" if args.depth_ablation else "locality.json")
        if not path.exists():
            s, model, acq, _ = state()
            with preserve_rng_state():
                reconstructions = []
                for region in ("I", "C"):
                    source = report[region]
                    if source is not None:
                        dec, = direct_decode(s, s._anchors[source["slot"]].latent.unsqueeze(0), report)
                        reconstructions.append({"region": region, "stored_identity": source["canonical"],
                                                "canonical_match": dec["canonical"] == source["canonical"],
                                                **dec})
            rows, work = [], []
            for steps in ((5, 10) if args.depth_ablation else (10,)):
                current, _, _, compute = draw_batches(
                    s, model, acq, report, task, seed, args.diagnostic_seed, per_source=10,
                    weights=(.95,) if args.depth_ablation else (.80, .95, .98),
                    experiment="bridge_depth" if args.depth_ablation else "weight_locality",
                    steps=steps, decode_start=True)
                rows.extend(current)
                work.append(compute)
            result = {"status": "complete" if rows else "unavailable", "center_reason": report["center_reason"],
                      "raw": rows, "reconstructions": reconstructions, "work": work,
                      "endpoint_oracle_calls": 0, "yields": locality_yields(rows)}
            write_json(path, result)
        result = read_json(path)
        rows = [{"task": task, "seed": seed, "checkpoint_evaluation": report["checkpoint_evaluation"], **row}
                for row in result["yields"]]
        if not rows:
            rows = [{"task": task, "seed": seed, "status": "unavailable", "reason": result["center_reason"]}]
        stage_output(shard, diag, "depth.csv" if args.depth_ablation else "locality.csv", rows,
                     ("task", "seed", "checkpoint_evaluation", "source", "weight", "attempts", "analogue_yield"))
        return result["status"]

    bank_path = diag / "bank.json"
    if stage == "propose":
        if bank_path.exists():
            document = read_json(bank_path)
            if sha(diag / "bank.pt") != document["tensor_sha256"]:
                raise ValueError("Proposal tensor checksum mismatch")
            return document["status"]
        from pilot_runtime import draw_batches, native_audit, save_tensors
        s, model, acq, rng = state()
        native, nx, nz = native_audit(s, model, acq, report, rng)
        raw, x, z, work = draw_batches(s, model, acq, report, task, seed, args.diagnostic_seed,
                                       per_source=20, weights=(.95,), experiment="master_bank")
        bank, losses = clean_bank(raw)
        nominees = nominations(bank)
        reason = availability(bank, report, nominees)
        save_tensors(diag / "bank.pt", {"features": x, "latents": z, "native_features": nx.cpu(),
                                       "native_latents": nz.cpu()})
        write_json(bank_path, {"status": "complete", "native_audit": native, "raw": raw, "clean": bank,
                              "nominees": nominees, "branch_unavailable_reason": reason, "losses": losses,
                              "audit": proposal_audit(raw), "work": work, "bank_key": digest_json(bank),
                              "tensor_sha256": sha(diag / "bank.pt"), "endpoint_oracle_calls": 0})
        return "complete"

    if not bank_path.exists():
        raise FileNotFoundError("Run propose before label or branches")
    data = read_json(bank_path)
    bank, nominees = data["clean"], data["nominees"]
    # One cap and cache for all diagnostic streams at this captured checkpoint.
    ledger = folder / "private_labels.json"
    if stage == "label":
        result = save_labels(bank, ledger, task, args.label_attempt_limit, args.distinct_label_limit)
        write_json(diag / "label.json", result)
        if result.get("errors"):
            raise RuntimeError(f"{len(result['errors'])} endpoint oracle evaluations failed; see private ledger")
        return result["status"]

    branch_file = diag / "branches.json"
    current_ledger = sha(ledger) if ledger.exists() else None
    previous = read_json(branch_file) if branch_file.exists() else {}
    if previous.get("bank_key") == data["bank_key"] and previous.get("ledger_sha256") == current_ledger:
        result = previous
    else:
        reveal, labeled = sealed_revealer(ledger, bank)
        reason = data["branch_unavailable_reason"]
        paths = None
        if reason is None and labeled != len(bank):
            reason = "incomplete_sealed_bank_labels"
        if reason is None:
            import torch
            from pilot_runtime import fit, load_tensors, preserve_rng_state, seed_python_numpy_and_torch
            if sha(diag / "bank.pt") != data["tensor_sha256"]:
                raise ValueError("Proposal tensor checksum mismatch")
            s, _, _, _ = state()
            x = load_tensors(diag / "bank.pt")["features"].to(s.reference.device)
            prefix = tuple(zip(report["prefix_canonical"], s._y, strict=True))

            def predict(observed, remaining, depth):
                with preserve_rng_state():
                    seed_python_numpy_and_torch(stable_seed(args.diagnostic_seed, task, seed,
                                                            report["checkpoint_evaluation"], "branch_fit", depth))
                    ids, scores = zip(*observed)
                    _, acq = fit(s.reference, torch.cat([s._features, x[list(ids)]]), s._y + list(scores))
                    with torch.no_grad():
                        return acq(x[[row["draw_id"] for row in remaining]]).reshape(-1).tolist()

            paths = branch_paths(bank, nominees, prefix, predict, reveal)
        contrasts = comparisons(paths, nominees)
        # Retrospective ranking is evaluated only after running the label-blind policies.
        ranking = ranking_results(data["raw"], bank, reveal, report["b_t"])
        result = {"status": "complete" if paths else "unavailable", "reason": reason, "paths": paths,
                  "first_choices": nominees, "contrasts": contrasts, "ranking": ranking,
                  "branch_assay_outcomes_revealed": sum(len(trace) - 1 for trace in paths.values()) if paths else 0,
                  "branch_new_oracle_calls": 0, "eligible_count": len(bank), "labels_available": labeled,
                  "bank_key": data["bank_key"], "ledger_sha256": current_ledger}
        write_json(branch_file, result)
    trace = [{"task": task, "seed": seed, "evaluation": report["checkpoint_evaluation"] + row["depth"],
              "policy": policy, **row}
             for policy in POLICIES for row in (result["paths"] or {}).get(policy, [])]
    if not trace:
        trace = [{"task": task, "seed": seed, "reason": result["reason"], "status": result["status"],
                  "eligible_count": result["eligible_count"], "labels_available": result["labels_available"]}]
    stage_output(shard, diag, "branch_trace.csv", trace, ("task", "seed", "policy", "depth", "best", "gain"))
    return result["status"]


def summarize(args):
    from collections import Counter
    from pilot_analysis import aggregate
    selector = f"{args.capture_mode}:{args.diagnostic_seed}"
    records = []
    for task, seed in product(args.tasks, args.seeds):
        shard = args.output_root / task / f"seed-{seed}"
        manifest = shard / "manifest.json"
        entry = read_json(manifest)["runs"].get(selector) if manifest.exists() else None
        row = {"task": task, "seed": seed, "reason": "capture_missing", "inventory": None}
        if (shard / "inventory.json").exists():
            doc = read_json(shard / "inventory.json")
            row["inventory"] = {key: doc.get(key) for key in ("status", "checkpoint_evaluation", "near_fraction",
                                                               "headroom", "low_contact", "native_audit")}
        if entry:
            folder = shard / entry["folder"]
            capture = read_json(folder / "capture.json")
            row.update({key: capture.get(key) for key in ("checkpoint_evaluation", "low_contact",
                       "headroom", "near_fraction", "cached_archive_scores", "prospective_prefix_attempts",
                       "replay_kind", "center_reason")})
            row.update(capture_status=capture["status"], reason=capture.get("reason") or "bank_missing")
            diag = folder / f"diagnostic-{args.diagnostic_seed}"
            if (diag / "locality.json").exists():
                row["locality"] = read_json(diag / "locality.json").get("yields", [])
            if (diag / "bank.json").exists():
                bank = read_json(diag / "bank.json")
                row.update(availability=bank["audit"], reason=bank.get("branch_unavailable_reason") or "branches_missing")
            for name in ("label", "branches"):
                if (diag / f"{name}.json").exists():
                    doc = read_json(diag / f"{name}.json")
                    row[name] = doc
                    if name == "branches":
                        row.update(reason=doc.get("reason"), contrasts=doc.get("contrasts", []))
        records.append(row)
    denominators = {}
    for task in args.tasks:
        all_task = [r for r in records if r["task"] == task]
        banks = [r["availability"] for r in all_task if "availability" in r]
        def region_counts(pools):
            counts = {}
            for region in ("I", "C", "outside_pair"):
                n = sum(p["eligible_destinations"].get(region, 0) > 0 for p in pools)
                counts[region] = {"checkpoints_with_eligible_candidate": n, "pools": len(pools),
                                  "fraction": n / len(pools) if pools else None}
            return counts

        budgets = {}
        for i, c in ((10, 0), (5, 5), (0, 10), (20, 0), (10, 10), (0, 20)):
            pools = [p for bank in banks for p in bank["equal_budget_allocations"]
                     if (p["I_attempts"], p["C_attempts"]) == (i, c) and p["reason"] is None]
            budgets[f"I{i}+C{c}"] = {"available": len(pools), "missing": len(banks) - len(pools),
                                     "destinations": region_counts(pools)}
        denominators[task] = {"attempted_shards": len(all_task),
                              "master_availability": region_counts([b["master"] for b in banks]),
                              "equal_budget_availability": budgets,
                              "branch_reasons": dict(Counter(r["reason"] or "complete" for r in all_task))}
    summary = args.output_root / "summary"
    with writer_lock(summary):
        write_json(summary / "summary.json", {"records": records, "denominators": denominators,
                   "effects": aggregate(records, args.tasks, args.seeds), "capture_mode": args.capture_mode,
                   "diagnostic_seed": args.diagnostic_seed,
                   "primary": {"contrast": "I minus pooled", "horizon": 10, "low_contact_only": True,
                               "include_agreement_zeros": True, "practical_effect": .01}})
        csv_rows(summary / "checkpoints.csv", [{key: value for key, value in row.items()
                                                if not isinstance(value, (dict, list))} for row in records])
        csv_rows(summary / "paired_contrasts.csv",
                 [{"task": r["task"], "seed": r["seed"], "low_contact": r.get("low_contact"), **c}
                  for r in records for c in r.get("contrasts", [])],
                 ("task", "seed", "low_contact", "left", "right", "horizon", "difference"))


def main():
    cli = parser()
    args = cli.parse_args()
    if min(args.prefix_call_limit, args.label_attempt_limit, args.distinct_label_limit, args.diagnostic_seed) < 0:
        cli.error("call caps and diagnostic seed must be nonnegative")
    if args.distinct_label_limit > 40 or args.label_attempt_limit > 40:
        cli.error("the primary label study allows at most 40 attempts and distinct labels per checkpoint")
    if args.prefix_call_limit > 310:
        cli.error("prospective capture allows at most 310 observations")
    args.tasks, args.seeds = list(dict.fromkeys(args.tasks)), list(dict.fromkeys(args.seeds))
    hashes, checkout = dependencies(args)
    # TDC resolves its existing oracle cache against the working directory.
    # CLI paths are resolved before moving to the imported original checkout.
    if (checkout / "src/hdbo_benchmark/solvers/afgg_seqflow.py").is_file():
        for key in ("AFGG_ROOT", "NFBO_ROOT", "AFGG_SEQFLOW_CKPT"):
            if os.environ.get(key):
                os.environ[key] = str(Path(os.environ[key]).resolve())
        os.chdir(checkout)
    stages = [stage for stage in args.stages if stage != "summarize"]
    if stages:
        for task, seed in product(args.tasks, args.seeds):
            run_shard(args, task, seed, stages, hashes)
    if "summarize" in args.stages:
        summarize(args)


if __name__ == "__main__":
    main()

