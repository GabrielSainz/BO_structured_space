"""Deterministic fixture for the CLI, branch replay, and durable ledgers."""

import copy
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import run_replay

run_replay.configure_imports()

import torch
from pilot_data import digest_json, read_json, write_json

from anchor_archive import ARMS, ORIGINAL_COUNTS, manifest_path, nominations_by_source
from anchor_bank import BANK_SIZE, build_bank
from anchor_native import NativeReplay
from anchor_paths import replay
from anchor_scores import ScoreCache, score_key
from anchor_summary import task_statistics


def molecule(i, source="I", key=None):
    key = key or f"mol-{i}"
    return {"canonical": key, "draw_id": i, "bank_index": i, "feature_index": i,
            "origin": "original", "source_region": source, "source_anchor_id": source, "sources": [source],
            "contributing_draw_ids": [i], "oracle_input": key, "mean": .25, "latent_std": .1,
            "log_ei": -float(i), "log_ei_status": "finite", "valid": True, "processor_substitution": False,
            "seen": False, "s_I": .1, "s_C": .2, "weight": .95, "stream_seed": i}


def fixture(task, seed, index, root):
    size = ORIGINAL_COUNTS[index]
    rows = [molecule(i, "I" if index >= 8 or i % 2 == 0 else "C") for i in range(size)]
    raw = rows + [molecule(i, "I") for i in range(size, 40 if index < 8 else 20)]
    first, counts = nominations_by_source(rows, raw)
    folder = root / task / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "private_labels.json", {})
    return {"task": task, "seed": seed, "capture": {"checkpoint_evaluation": 40, "prefix_canonical": ["prefix"],
            "b_t": .2, "I": {"anchor_id": "I"}, "C": {"anchor_id": "C"} if index < 8 else None,
            "center_reason": None if index < 8 else "no_distinct_live_challenger", "replay_kind": "fixture",
            "stall_incumbent_identity": "prefix"}, "rows": rows, "first": first, "source_counts": counts,
            "history": {}, "folder": folder, "manifest": str(folder / "manifest.json"),
            "hashes": {"snapshot": f"checkpoint-{index}"}, "diagnostic_seed": 20261205,
            "bank": {"raw": raw, "bank_key": f"original-{index}", "branch_unavailable_reason": "old_region_flag"},
            "tensors": {"features": torch.zeros(len(raw), 2048, dtype=torch.float64),
                        "latents": torch.zeros(len(raw), 2, 2)}}


def draw(source, position, draw_id, stream):
    row = molecule(draw_id, source)
    row.update(position_within_source=position, stream_seed=stream)
    return row, {"features": torch.full((1, 2048), draw_id, dtype=torch.float64),
                 "latents": torch.zeros(1, 2, 2)}, {"rollout_elapsed_seconds": .01}


class FixtureNative:
    def __init__(self, case, device):
        self.configuration = {"device": device, "backend": "fixture"}
        self.differences, self.code_hashes = {}, {}
        self.source_readouts = {}

    draw = staticmethod(draw)

    @staticmethod
    def predictor(features):
        def rank(observed, remaining, depth, fit_done):
            assert depth == len(observed) + 1 and len(remaining) == BANK_SIZE - len(observed)
            assert not ({i for i, _ in observed} & {r["feature_index"] for r in remaining})
            fit_done()
            direction = 1 if observed[0][1] > .2 else -1
            return [(direction * r["draw_id"], .25, .1) for r in remaining]

        return rank


class AnchorSourceTests(unittest.TestCase):
    def test_overlap_uses_clean_representative_and_original_order(self):
        a = molecule(0)
        other = molecule(1, "C")
        other["log_ei"] = a["log_ei"]
        duplicate = molecule(2, "C", key=a["canonical"])
        a.update(contributing_draw_ids=[0, 2], sources=["I", "C"], destination="outside_pair")
        first, counts = nominations_by_source([a, other], [a, other, duplicate])
        self.assertEqual(first["I"]["canonical"], first["C"]["canonical"])
        self.assertEqual(first["C"]["source_draw_ids"], [2])
        self.assertEqual(first["C"]["tied_representative_draw_ids"], [0, 1])
        self.assertEqual(counts["C"], {"raw": 2, "clean": 2, "rankable": 2})
        a.update(log_ei=None, log_ei_status="-inf")
        first, _ = nominations_by_source([a], [a, duplicate])
        self.assertEqual(first["I"]["canonical"], a["canonical"])

    def test_manifest_map_and_missing_challenger(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mapping = root / "map.json"
            write_json(mapping, {"schema": 1, "manifests": {"scaffold_hop/4": "other/manifest.json"}})
            self.assertEqual(manifest_path(mapping, "scaffold_hop", 4), root / "other" / "manifest.json")
            case = fixture("scaffold_hop", 4, 8, root)
            self.assertIsNone(case["first"]["C"])
            self.assertEqual(case["source_counts"]["C"]["raw"], 0)

    def test_extension_cap_applies_across_an_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case = fixture("drd2_docking", 1, 0, root)
            called = []

            def unusable(source, position, draw_id, stream):
                called.append((source, position, stream))
                if len(called) == 6:
                    raise KeyboardInterrupt()
                row, tensors, work = draw(source, position, draw_id, stream)
                row["canonical"] = "prefix"  # Prefix exclusion independent of archived seen flag.
                return row, tensors, work

            with self.assertRaises(KeyboardInterrupt):
                build_bank(case, root, "input", unusable)
            bank, _ = build_bank(case, root, "input", unusable)
            self.assertEqual(bank["status"], "extension_cap_short_bank")
            self.assertEqual(len(bank["content"]["rows"]), 39)
            self.assertEqual(len(called), 160)
            self.assertEqual(len({record[2] for record in called}), 160)
            self.assertTrue(set(range(40)).isdisjoint(record[2] for record in called))
            self.assertEqual(sum(r[0] == "I" for r in called), 80)
            self.assertEqual(sum(r[0] == "C" for r in called), 80)
            self.assertEqual(read_json(root / "generation.json")["attempts"][5]["status"], "ambiguous")
            self.assertEqual(build_bank(case, root, "input", None)[0]["bank_key"], bank["bank_key"])
            with self.assertRaisesRegex(ValueError, "different inputs"):
                build_bank(case, root, "changed", None)

    def test_reuse_zero_and_resume_oracle_receipt(self):
        with tempfile.TemporaryDirectory() as temp, patch("anchor_scores.chemical", side_effect=lambda raw: (raw, None)):
            ledger = Path(temp) / "private.json"
            provenance = {"version": "first"}
            calls = []

            def score(raw):
                calls.append(raw)
                return 0.

            selected = molecule(0)
            cache = ScoreCache(ledger, {}, provenance, score)
            self.assertEqual(cache.reveal(selected, "I", 0), (0., "fresh"))
            cache = ScoreCache(ledger, {}, provenance, score)
            self.assertEqual(cache.reveal(selected, "I", 0), (0., "fresh"))
            self.assertEqual(cache.reveal(selected, "C", 1), (0., "shared_cache"))
            self.assertEqual(calls, [selected["canonical"]])
            archived = {score_key(provenance, "mol-1"): .5}
            self.assertEqual(ScoreCache(ledger, archived, provenance, score).reveal(molecule(1), "I", 0), (.5, "archive_cache"))
            self.assertEqual(ScoreCache(ledger, archived, {"version": "other"}, score).reveal(molecule(1), "I", 0), (0., "fresh"))

    def test_lost_oracle_receipt_remains_charged(self):
        with tempfile.TemporaryDirectory() as temp, patch("anchor_scores.chemical", side_effect=lambda raw: (raw, None)):
            ledger = Path(temp) / "private.json"
            cache = ScoreCache(ledger, {}, {"version": 1}, lambda _: self.fail("Call must never be repeated"))
            selected = molecule(0)
            with patch.object(cache, "score_one", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    cache.reveal(selected, "I", 0)
            with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                cache.reveal(selected, "I", 0)
            self.assertEqual(len(read_json(ledger)), 1)

    def test_equal_nominee_and_label_blind_sequential_path(self):
        rows = [molecule(i, "I") for i in range(8)]
        nominees = {arm: rows[0] for arm in ARMS}
        state = {"input_key": "fixture", "bank_key": "bank", "paths": {
            arm: [{"depth": 0, "best": .3, "gain": 0.}] for arm in ARMS}, "pending": None, "fits": []}
        saved = None

        def save():
            nonlocal saved
            saved = copy.deepcopy(state)

        def predict(observed, remaining, depth, fit_done):
            self.assertEqual(len(observed), depth - 1)
            self.assertEqual(len(remaining), len(rows) - len(observed))
            self.assertTrue(all("score" not in row for row in remaining))
            self.assertNotIn(999, [score for _, score in observed])
            self.assertEqual(observed[0], (0, 0.))
            fit_done()
            return [(r["draw_id"], 0., 1.) for r in remaining]

        def reveal(row, receipt):
            self.assertEqual(saved["pending"]["receipt"], receipt)
            self.assertEqual(saved["pending"]["row"]["canonical"], row["canonical"])
            return {0: 0., 7: .25, 6: .5, 5: .1, 1: 999.}[row["draw_id"]], "archive_cache"

        replay(state, rows, nominees, predict, reveal, save, 4)
        self.assertEqual(state["paths"]["I"], state["paths"]["C"])
        self.assertEqual([row.get("draw_id") for row in state["paths"]["I"]], [None, 0, 7, 6, 5])
        self.assertEqual(len(state["fits"]), 6)
        self.assertEqual(state["paths"]["I"][-1]["best"], .5)

    def test_native_predictor_uses_prefix_branch_scores_and_remaining_features(self):
        native = NativeReplay.__new__(NativeReplay)
        native.case = {"task": "drd2_docking", "seed": 1, "diagnostic_seed": 20261205}
        native.capture = {"checkpoint_evaluation": 40}
        native.ref = type("Ref", (), {"device": "cpu"})()
        native.s = type("Solver", (), {"_features": torch.tensor([[10.], [11.]]), "_y": [.1, .2]})()

        def fit(ref, x, scores):
            self.assertEqual(x.flatten().tolist(), [10., 11., 2.])
            self.assertEqual(scores, [.1, .2, .7])
            model = type("Model", (), {"posterior": lambda _, q, observation_noise: type(
                "Posterior", (), {"mean": -q, "variance": torch.ones_like(q)})()})()
            return model, lambda q: q + max(scores)

        with patch("anchor_native.runtime.fit", side_effect=fit):
            fit_done = unittest.mock.Mock()
            predict = native.predictor(torch.tensor([[0.], [1.], [2.]]))
            values = predict(((2, .7),), [{"feature_index": 0}, {"feature_index": 1}], 2, fit_done)
        fit_done.assert_called_once()
        self.assertGreater(values[1][0], values[0][0])
        self.assertLess(values[1][1], values[0][1])

    @unittest.skipUnless(os.environ.get("AFGG_ROOT"), "optional reference GP check requires AFGG_ROOT")
    def test_reference_gp_reranks_after_different_first_scores(self):
        import sys
        from types import SimpleNamespace

        import pilot_runtime as runtime

        sys.path.insert(0, os.environ["AFGG_ROOT"])
        from afgg.bo_module import build_gp_trainer

        # The reference acquisition module sets Torch's default dtype at import.
        with runtime.native._double_precision_defaults():
            from afgg.d_af import EIWrapper

        native = NativeReplay.__new__(NativeReplay)
        native.case = {"task": "drd2_docking", "seed": 1, "diagnostic_seed": 20261205}
        native.capture = {"checkpoint_evaluation": 40}
        x = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.],
                          [1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 1.]], dtype=torch.float64)
        device = torch.device("cpu")
        native.ref = SimpleNamespace(device=device, fit_gp=build_gp_trainer("tanimoto", device, noise_min=1e-4).fit,
                                     acquisition=EIWrapper)
        native.s = SimpleNamespace(_features=x[:3], _y=[.1, .2, .3])
        predict = native.predictor(x)
        remaining = [{"feature_index": i} for i in (4, 5)]
        low = predict(((3, .15),), remaining, 2, lambda: None)
        high = predict(((3, .85),), remaining, 2, lambda: None)
        self.assertNotEqual(low, high)
        with runtime.preserve_rng_state():
            runtime.seed_python_numpy_and_torch(runtime.stable_seed(20261205, "drd2_docking", 1, 40, "branch_fit", 2))
            _, acquisition = runtime.fit(native.ref, x[:4], [.1, .2, .3, .85])
            torch.testing.assert_close(torch.tensor([row[0] for row in high], dtype=torch.float64), acquisition(x[4:]).flatten())

    def test_statistics_use_paired_sample_sd(self):
        task = "drd2_docking"
        pairs = [{"task": task, "horizon": 50, "I_gain": .2, "C_gain": .1, "I_minus_C": .1},
                 {"task": task, "horizon": 50, "I_gain": .2, "C_gain": .3, "I_minus_C": -.1},
                 {"task": task, "horizon": 50, "I_gain": .9, "C_gain": None, "I_minus_C": None}]
        inventory = [{"task": task, "planned": True}] * 3
        row = task_statistics(inventory, pairs)[-1]
        self.assertEqual((row["n_paired"], row["n_planned"], row["I_wins"], row["C_wins"]), (2, 3, 1, 1))
        self.assertAlmostEqual(row["I_minus_C_sample_sd"], .02 ** .5)
        self.assertEqual(row["I_gain_mean"], .2)
        self.assertIsNone(task_statistics(inventory, pairs[:1])[-1]["I_minus_C_sample_sd"])

    def test_cli_fixture_pause_resume_and_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "archive", root / "release"
            data = {(task, seed): fixture(task, seed, i, source) for i, (task, seed) in enumerate(run_replay.CASES)}
            args = ["--input-root", str(source), "--output-root", str(output), "--steps-per-arm", "50", "--bank-size", "80"]
            provenance = {"oracle_version": "test"}

            def get_case(input_root, selector, task, seed, history_root, output_root):
                return copy.copy(data[task, seed])

            def labels(case):
                from pilot_data import sha

                return provenance, {row["canonical"]: (.1 if i != 1 else .4) for i, row in enumerate(case["rows"])}, sha(
                    case["folder"] / "private_labels.json")

            with (patch("anchor_archive.read_case", side_effect=get_case), patch("anchor_scores.archive_labels", side_effect=labels),
                  patch("anchor_native.NativeReplay", FixtureNative), patch("pilot_runtime.oracle_provenance", return_value=provenance),
                  patch("pilot_runtime.new_oracle", return_value=object()), patch("pilot_runtime.scalar_oracle", return_value=0.),
                  patch("anchor_scores.chemical", side_effect=lambda raw: (raw, None)), redirect_stdout(io.StringIO()),
                  redirect_stderr(io.StringIO())):
                self.assertEqual(run_replay.main(["inventory", *args]), 0)
                release = read_json(output / "release.json")
                self.assertEqual(release["inventory"][8]["status"], "planned_exclusion")
                self.assertEqual(run_replay.main(["case", *args, "--case-index", "8"]), 0)
                shard = ["case", *args, "--case-index", "0", "--resume"]
                self.assertEqual(run_replay.main([*shard, "--stop-after-depth", "2"]), 2)
                self.assertEqual(run_replay.main(["summarize", *args]), 2)
                first = read_json(output / "accounting.json")["shards"][0]
                self.assertEqual(first["logical_evaluations"], 4)
                self.assertEqual(first["extension_attempts"], 60)
                self.assertEqual(run_replay.main([*shard, "--device", "other"]), 2)
                self.assertEqual(run_replay.main(shard), 0)
                self.assertEqual(run_replay.main(shard), 0)
                self.assertEqual(run_replay.main(["summarize", *args]), 2)
                total = read_json(output / "accounting.json")["totals"]
                self.assertEqual(total["logical_evaluations"], 100)
                self.assertEqual(total["gp_fits"], 98)
                self.assertEqual(total["extension_attempts"], 60)
                self.assertEqual(total["fresh_oracle_successes"], total["fresh_oracle_attempts"])
                self.assertEqual(total["fresh_reveals"] + total["cache_hits"], 100)
                self.assertTrue((output / "paired_trajectories.png").is_file())
                state = read_json(output / "drd2_docking" / "seed-1" / "progress.json")
                self.assertNotEqual(state["paths"]["I"][2]["canonical"], state["paths"]["C"][2]["canonical"])
                self.assertEqual(state["input_key"], digest_json(state["settings"]))


if __name__ == "__main__":
    unittest.main()
