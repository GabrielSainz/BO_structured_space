#!/usr/bin/env python3
"""Entry point for the fixed-bank and paired-guidance PMO pilot."""

import argparse
import os
import sys
from pathlib import Path


REGION_PILOT = Path(os.environ.get(
    "PMO_REGION_CODE", Path(__file__).resolve().parents[1] / "afgg_region_pilot"))
sys.path.insert(0, str(REGION_PILOT.resolve()))

from hdbo_benchmark.evaluation.metric_io import io_path  # noqa: E402
from pilot_data import writer_lock  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Separate output directory shared by stages")
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("prepare", "smoke", "offline"):
        command = commands.add_parser(mode)
        command.add_argument("--afgg-root", type=Path, default=os.environ.get("AFGG_ROOT"))
    for mode in ("verify-checkpoint", "guidance"):
        command = commands.add_parser(mode)
        command.add_argument("--checkpoint-manifest", type=Path, required=True)
        command.add_argument("--selector", default="replay:20261205")
        command.add_argument("--task", choices=("drd2_docking", "scaffold_hop"), default="drd2_docking")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu" if mode == "verify-checkpoint" else "cuda")
        command.add_argument("--diagnostic-seed", type=int, default=42)
    commands.add_parser("summarize", help="Recreate reports from saved labels and predictions")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.command in ("prepare", "smoke", "offline"):
        if args.afgg_root is None:
            parser.error("set AFGG_ROOT or pass --afgg-root to the extracted reference")
        from design import offline_reference, prepare
        from offline import run_stage
        from report import report_offline

        with writer_lock(run):
            root = args.afgg_root.resolve()
            if args.command == "prepare":
                bank = prepare(root, run, offline_reference(root))
                print(f"Frozen {bank['eligible_canonical_count']} eligible source identities into a "
                      f"1,000-molecule bank and {len(bank['panels'])} regional panels", flush=True)
            else:
                smoke = args.command == "smoke"
                run_stage(root, run, smoke=smoke)
                report_offline(run, smoke=smoke)
    elif args.command in ("verify-checkpoint", "guidance"):
        from guidance import run_guidance
        from report import report_guidance

        with writer_lock(run / "guidance" / args.task):
            try:
                run_guidance(run, args.checkpoint_manifest.resolve(), args.selector, args.task, args.device,
                             args.diagnostic_seed, verify_only=args.command == "verify-checkpoint")
            finally:
                if args.command == "guidance":
                    report_guidance(run)
    else:
        from report import report_guidance, report_offline

        with writer_lock(run):
            if io_path(run / "main" / "completed.json").exists():
                report_offline(run)
            if io_path(run / "smoke" / "completed.json").exists():
                report_offline(run, smoke=True)
            report_guidance(run)


if __name__ == "__main__":
    main()
