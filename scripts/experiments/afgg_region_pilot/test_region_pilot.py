"""Targeted regional-pilot checks. No PMO calls, and no checkpoint download."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import selfies
import torch

from hdbo_benchmark.solvers import afgg_seqflow as native
from hdbo_benchmark.utils.logging.candidate_diagnostics import preserve_rng_state

from pilot_analysis import (
    availability, branch_paths, clean_bank, comparisons, locality_yields, nominations,
    proposal_audit, save_labels, sealed_revealer,
)
from pilot_data import centers, inventory, membership
from pilot_runtime import (
    Recorder, controlled, endpoint, fit, mix_starts, native_audit, restore, rng_state,
    save_tensors, set_rng, source_row,
)
from run_pilot import run_stage


def row(index, source="I", i=.5, c=.1, **fields):
    raw = "C" * (index + 2)
    return {"draw_id": index, "canonical": raw, "oracle_input": raw, "valid": True,
            "processor_substitution": False, "seen": False, "log_ei": -index,
            "source_region": source, "source_anchor_id": source, "position_within_source": index + 1,
            **membership(i, c), **fields}


class PilotTests(unittest.TestCase):
    def test_inclusive_overlap_tie_and_outside(self):
        tie = membership(.50, .50)
        self.assertEqual(tie["destination"], "I")
        self.assertTrue(tie["near_I"] and tie["near_C"])
        self.assertEqual(membership(.50, .51)["destination"], "C")
        self.assertEqual(membership(.49, .49)["destination"], "outside_pair")
        self.assertEqual(membership(None, None, valid=False)["destination"], "invalid_fingerprint")

    def test_missing_challenger_and_anchor_tie(self):
        rows = [{"slot": i, "canonical": "CCO", "score": .8, "evaluation": evaluation,
                 "latent_available": True} for i, evaluation in enumerate((5, 2))]
        report = centers(rows, .8)
        self.assertEqual(report["I"]["slot"], 1)
        self.assertEqual(report["center_reason"], "no_distinct_live_challenger")
        self.assertIsNone(report["C"])
        self.assertEqual(membership(.50, None)["destination"], "I")
        self.assertIsNone(membership(.50, None)["near_C"])
        self.assertEqual(membership(.20, None)["destination"], "outside_incumbent")

    def test_clean_pool_and_origin_distinct_from_destination(self):
        c_to_i = row(0, "C")
        duplicate = {**c_to_i, "draw_id": 1, "source_region": "I", "log_ei": 50}
        invalid = {**row(2), "valid": False}
        substituted = {**row(3), "valid": False, "processor_substitution": True}
        seen = {**row(4), "seen": True}
        outside = row(5, "C", .1, .2)
        bank, losses = clean_bank([c_to_i, duplicate, invalid, substituted, seen, outside])
        self.assertEqual(losses, {"duplicate": 1, "invalid": 1, "substitution": 1, "previously_seen": 1})
        self.assertEqual(nominations(bank)["I"]["source_region"], "C")
        self.assertEqual(bank[0]["contributing_draw_ids"], [0, 1])
        self.assertIn(outside["canonical"], {r["canonical"] for r in bank})
        self.assertEqual(nominations([{**outside, "log_ei": 1}, *bank])["pooled"]["destination"], "outside_pair")

    def test_processor_substitution_and_genuine_toluene(self):
        pair = {"I": {"raw": "Cc1ccccc1"}, "C": None}
        genuine = endpoint(selfies.encoder("Cc1ccccc1"), "Cc1ccccc1", pair)
        self.assertTrue(genuine["valid"])
        self.assertFalse(genuine["processor_substitution"])
        invalid = endpoint("", "Cc1ccccc1", pair)
        self.assertTrue(invalid["processor_substitution"])
        self.assertFalse(invalid["valid"])

    def test_fixed_prefix_allocations_are_repeatable(self):
        rows = [row(i, "I") for i in range(20)] + [
            {**row(i + 20, "C", .2, .5), "position_within_source": i + 1} for i in range(20)]
        before = copy.deepcopy(rows)
        report = proposal_audit(rows)
        self.assertEqual(report, proposal_audit(rows))
        self.assertEqual(before, rows)
        self.assertEqual([r["raw_count"] for r in report["prefixes"]], [1, 5, 10, 20] * 2)
        self.assertEqual([r["raw_count"] for r in report["equal_budget_allocations"]], [10] * 3 + [20] * 3)
        missing = proposal_audit(rows[:20])
        self.assertEqual(missing["equal_budget_allocations"][1]["reason"], "source_unavailable")

    def test_branches_use_only_prior_observations_and_agree(self):
        bank = [row(0), row(1, "C", .1, .81)] + [row(i, "I", .1, .1) for i in range(2, 22)]
        nominees = nominations(bank)
        self.assertIsNone(availability(bank, {"center_reason": None}, nominees))
        used, names = [], []
        labels = {r["canonical"]: index / 25 for index, r in enumerate(bank)}
        prefix = (("N", .25), ("O", .1))

        def reveal(key):
            used.append(key)
            return labels[key]

        def predict(observed, remaining, depth):
            self.assertEqual(len(observed), depth - 1)
            self.assertEqual([bank[i]["canonical"] for i, _ in observed], used[-(depth - 1):])
            self.assertTrue(all("score" not in candidate for candidate in remaining))
            self.assertTrue(all(i not in {r["draw_id"] for r in remaining} for i, _ in observed))
            if depth == 2:
                names.append(observed[0][0])
            return [r["draw_id"] if observed[0][0] == 1 else -r["draw_id"] for r in remaining]

        result = branch_paths(bank, nominees, prefix, predict, reveal)
        self.assertEqual(names, [0, 1, 0])
        self.assertEqual(result["I"], result["pooled"])
        self.assertNotEqual(result["I"][2]["candidate"], result["C"][2]["candidate"])
        self.assertEqual(len(used), 30)
        self.assertEqual(prefix, (("N", .25), ("O", .1)))
        contrasts = comparisons(result, nominees)
        self.assertTrue(all(r["difference"] == 0 for r in contrasts if r["first_actions_agree"]))

    def test_zero_label_reused_and_attempt_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "private.json"
            with patch("pilot_runtime.oracle_provenance", return_value={"mock": True}), patch(
                "pilot_runtime.new_oracle", return_value=lambda _: [[0.]]
            ) as factory:
                bank = [row(0), row(1)]
                result = save_labels(bank, path, "drd2_docking", 1, 1)
                self.assertEqual(result["new_attempts"], 1)
                self.assertEqual(result["effective_distinct_labels"], 1)
                repeat = save_labels(bank, path, "drd2_docking", 1, 1)
                self.assertEqual(repeat["new_attempts"], 0)
                self.assertEqual(repeat["cache_hits"], 1)
                self.assertEqual(factory.call_count, 1)
                reveal, n = sealed_revealer(path, bank)
                self.assertEqual((reveal(bank[0]["canonical"]), n), (0., 1))
                with self.assertRaises(KeyError):
                    reveal(bank[1]["canonical"])

    def test_inventory_and_locality_do_not_require_oracle(self):
        with patch("pilot_runtime.new_oracle", side_effect=AssertionError("oracle must be sealed")):
            self.assertEqual(inventory(None, "drd2_docking", 1)["oracle_calls"], 0)
            r = {**row(0), "experiment": "mock", "bridge_steps": 10, "source_identity": "N",
                 "weight": .95, "decoded_start": {"s_I": .8, "valid": True}}
            result, = locality_yields([r])
            self.assertEqual(result["analogue_yield"], 1)
            self.assertEqual(result["endpoint_oracle_calls"], 0)

    def test_inventory_reads_stall_export_without_claiming_replay(self):
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "8701.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("report/tables/drd2_docking.csv",
                                 "task,seed,checkpoint_evaluation\ndrd2_docking,1,40\n")
            result = inventory(path, "drd2_docking", 1)
            self.assertEqual(result["checkpoint_evaluation"], 40)
            self.assertEqual(result["status"], "archive_unavailable")
            self.assertEqual(result["oracle_calls"], 0)

    def test_start_mixture_endpoints_and_independent_rows(self):
        z = torch.ones(8, 2, 3)
        eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(mix_starts(eps, list(z), [0.] * 8), eps))
        self.assertTrue(torch.equal(mix_starts(eps, list(z), [1.] * 8), z))
        mix = mix_starts(eps, list(z), [.8] * 8)
        torch.testing.assert_close(mix, .8 * z + .6 * eps)
        self.assertEqual(len(torch.unique(mix.flatten(1), dim=0)), 8)

    def test_mock_fixed_bank_workflow(self):
        """Check serialization, assay caps and resubmission with a labeled mock bank."""
        import shutil
        from hdbo_benchmark.evaluation.metric_io import read_json

        with tempfile.TemporaryDirectory() as temp:
            shard = Path(temp)
            diag = shard / "diagnostic-17"
            args = SimpleNamespace(depth_ablation=False, diagnostic_seed=17,
                                   label_attempt_limit=40, distinct_label_limit=40)
            report = {"I": None, "C": None, "center_reason": None, "checkpoint_evaluation": 40,
                      "prefix_canonical": ["N"], "b_t": .10}
            runtime = SimpleNamespace(device=torch.device("cpu"))
            solver = SimpleNamespace(reference=runtime, _features=torch.zeros(1, 1, dtype=torch.float64), _y=[.10])
            raw = [row(i, "I") if i < 10 else row(i, "I", .1, .1) for i in range(20)] + [
                {**row(i, "C", .1, .51), "position_within_source": i - 19} for i in range(20, 40)]
            features = torch.arange(40, dtype=torch.float64).unsqueeze(1)

            def draws(*args, **kwargs):
                if kwargs["experiment"] == "master_bank":
                    return raw, features, features, {"raw_endpoints": 40}
                locality = []
                for source in ("I", "C"):
                    for weight, near_count in ((.8, 2), (.95, 4), (.98, 3)):
                        for k in range(10):
                            i, c = (.51, .1) if source == "I" else (.1, .51)
                            if k >= near_count:
                                i = c = .1
                            locality.append({**row(len(locality), source, i, c), "weight": weight,
                                             "experiment": "mock_weight_locality", "bridge_steps": 10,
                                             "source_identity": "N", "decoded_start": {"s_I": .9, "s_C": .9,
                                                                                      "valid": True}})
                return locality, None, None, {"raw_endpoints": 60}

            def fake_oracle(smiles):
                return [[len(smiles.item()) / 50]]

            def fake_fit(ref, x, scores):
                return None, lambda query: query.flatten() * (1 if scores[-1] > .2 else -1)

            with patch("pilot_runtime.draw_batches", side_effect=draws), patch(
                "pilot_runtime.native_audit", return_value=({"oracle_calls": 0}, features[:10], features[:10])
            ), patch("pilot_runtime.oracle_provenance", return_value={"mock": True}), patch(
                "pilot_runtime.new_oracle", return_value=fake_oracle
            ) as factory, patch("pilot_runtime.fit", side_effect=fake_fit) as fitter:
                state = lambda: (solver, None, None, None)
                for stage in ("locality", "propose", "label", "branches"):
                    result = run_stage(stage, args, "drd2_docking", 1, shard, shard, diag, report, state)
                    self.assertEqual(result, "complete")
                self.assertEqual(factory.call_count, 1)
                self.assertEqual(fitter.call_count, 27)
                for stage in ("locality", "propose", "label", "branches"):
                    run_stage(stage, args, "drd2_docking", 1, shard, shard, diag, report, state)
                self.assertEqual(factory.call_count, 1)
                self.assertEqual(fitter.call_count, 27)
            self.assertEqual(read_json(diag / "label.json")["new_attempts"], 0)
            self.assertEqual(read_json(diag / "label.json")["total_attempts"], 40)
            self.assertEqual(read_json(diag / "branches.json")["branch_assay_outcomes_revealed"], 30)
            yields = read_json(diag / "locality.json")["yields"]
            self.assertEqual([r["analogue_yield"] for r in yields], [.2, .4, .3] * 2)
            if evidence := os.environ.get("AFGG_PILOT_MOCK_OUTPUT"):
                shutil.copytree(shard, evidence)


class MockFlow:
    def sample_prior(self, n):
        return torch.randn(n, 2, 3)

    def tokens_to_selfies(self, tokens):
        return [selfies.encoder("C" * (int(t[0]) + 1)) for t in tokens]

    def decode(self, latents, max_batch):
        tokens = (latents[:, :, 0] > 0).long()
        return tokens, torch.nn.functional.one_hot(tokens, num_classes=2).float()


def mock_process(structures):
    raws = [selfies.decoder(s) for s in structures]
    return torch.tensor([[len(smiles)] for smiles in raws], dtype=torch.float64), raws


def mock_state(rollout):
    flow = MockFlow()
    ref = SimpleNamespace(rollout=rollout, flow=flow, device=torch.device("cpu"),
                          process=SimpleNamespace(selfies_list_to_fingerprint_tensors=mock_process))
    solver = Recorder(None, ["CC"], [[.8]], reference=ref, initial_selfies=[selfies.encoder("CC")],
                      initial_latents=torch.ones(1, 2, 3))
    solver._prediction = lambda *a: {
        "mean": 0., "latent_std": 1., "predictive_std": 1., "analytic_expected_improvement": 0.,
        "missing_reason": {},
    }
    source = {"raw": "CC", "canonical": "CC", "slot": 0, "anchor_id": "i"}
    return solver, {"I": source, "C": None, "live_anchors": [source]}


class NativeAdapterTests(unittest.TestCase):
    def test_native_ten_selection_fallback_and_rng(self):
        def rollout(flow, starts, **kwargs):
            calls.append((starts.clone(), kwargs))
            tokens = sequence.repeat(1, 2)
            return starts, torch.nn.functional.one_hot(tokens, num_classes=2), {"ess": [1.] * 10}

        for fallback in (False, True):
            with self.subTest(fallback=fallback), preserve_rng_state():
                calls = []
                sequence = torch.tensor([[1], [1], [0], [1], [1], [1], [1], [1], [1], [1]])
                if fallback:
                    sequence.fill_(1)
                solver, pair = mock_state(rollout)
                rng = rng_state()
                acquisition = lambda x: x.reshape(-1)
                baseline = native.AFGGSeqFlow._propose(solver, acquisition)
                set_rng(rng)
                raw = solver.reference.flow.sample_prior(10)
                set_rng(rng)
                audit, _, _ = native_audit(solver, None, acquisition, pair, rng)
                self.assertTrue(torch.equal(rng[2], torch.get_rng_state()))
                self.assertEqual([r["scheduled_slot"] for r in audit["rows"]], baseline[1])
                self.assertEqual(baseline[1], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
                self.assertEqual(audit["selected_draw_id"], baseline[0])
                self.assertEqual(baseline[0], 0 if fallback else 2)
                self.assertEqual(audit["fallback"], fallback)
                torch.testing.assert_close(calls[0][0][2:], raw[2:])
                torch.testing.assert_close(calls[0][0], calls[1][0])
                self.assertEqual(calls[0][1]["q"], 1)

    @unittest.skipUnless(os.environ.get("AFGG_ROOT"), "original reference checkout not configured")
    def test_same_start_grid_rng_matches_external_bridge(self):
        import sys
        sys.path.insert(0, os.environ["AFGG_ROOT"])
        try:
            from afgg.seqflow_rollout import a_schedule, vp_guided_rollout
        finally:
            sys.path.pop(0)
        solver, pair = mock_state(vp_guided_rollout)
        stream = 42
        sources = [source_row(pair["I"], i, i + 1, .95, source_region="I") for i in range(2)]
        acquisition = lambda x: x.reshape(-1)
        with patch.object(solver, "black_box", side_effect=AssertionError("zero oracle calls")):
            _, _, actual, work = controlled(solver, None, acquisition, pair, sources, stream=stream,
                                            steps=10, decode_start=True)
            from poli.core.util.seeding import seed_python_numpy_and_torch
            with preserve_rng_state():
                seed_python_numpy_and_torch(stream)
                prior = solver.reference.flow.sample_prior(2)
                start = mix_starts(prior, [solver._anchors[0].latent] * 2, [.95] * 2)
                expected, _, _ = vp_guided_rollout(
                    solver.reference.flow, start, n_steps=10, n_samples=64, a_min=.9, a_max=.9999,
                    log_tilt_fn=lambda tokens: acquisition(solver._features_for_tokens(tokens)[1]),
                    gamma_fn=lambda _: 2., update="mean", renorm=True, decode_max_batch=1024, q=1)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertEqual(work["guidance_acquisition_rows"], 2 * 64 * 10)
        self.assertEqual(work["additional_start_decoded_rows"], 2)
        self.assertNotEqual(a_schedule(5, .9, .9999), a_schedule(10, .9, .9999)[5:])

    @unittest.skipUnless(os.environ.get("AFGG_ROOT"), "original reference checkout not configured")
    def test_restore_fitted_gp_without_refitting(self):
        import sys
        from pilot_data import sha
        sys.path.insert(0, os.environ["AFGG_ROOT"])
        try:
            from afgg.bo_module import build_gp_trainer
            with native._double_precision_defaults():
                from afgg.d_af import EIWrapper
        finally:
            sys.path.pop(0)
        device = torch.device("cpu")
        trainer = build_gp_trainer("tanimoto", device, noise_min=1e-4)
        ref = SimpleNamespace(device=device, fit_gp=trainer.fit, acquisition=EIWrapper)
        features = torch.eye(4, dtype=torch.float64)
        scores = [.15, .12, .81, .2]
        model, acq = fit(ref, features, scores)
        query = torch.tensor([[1., 1., 0., 0.], [0., 1., 1., 0.]], dtype=torch.float64)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "snapshot.pt"
            save_tensors(path, {"features": features, "scores": scores, "latents": [], "seen": [],
                                "generated": [], "gp_state": model.state_dict(), "post_fit_rng": rng_state()})
            report = {"configuration": {"n_initial": 4}, "snapshot_sha256": sha(path),
                      "live_anchors": [], "prefix_selfies": []}
            restored, _, restored_acq, _ = restore(folder, report, ref)
        self.assertIs(trainer.model, model)
        self.assertEqual(restored._y, scores)
        with torch.no_grad():
            torch.testing.assert_close(acq(query), restored_acq(query), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

