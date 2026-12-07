"""Focused tests. Only the reference-parity checks need AFGG_ROOT."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import selfies
import torch
from rdkit.Chem import rdMolDescriptors

import run_pilot  # Adds the sibling regional pilot to the import path.
from hdbo_benchmark.evaluation.metric_io import write_json
from design import choose_panels, eligible_pool, molecule, offline_reference
from guidance import matched_bridge, summarize_guidance
from offline import Labels, fit_gp, fit_plan, gp_predictions, metrics, nearest
from report import aggregate_global, cliff_counts, figure, high_similarity_pairs, region_and_cliff_table, score_metrics
import pilot_runtime as runtime
from poli.core.util.seeding import seed_python_numpy_and_torch


class DesignAndMetrics(unittest.TestCase):
    def test_locked_splits_and_equal_budget(self):
        source = [f"global{i}" for i in range(1000)]
        train = source[:800]
        bank = {"training_orders": {"1": train, "2": train[::-1], "3": train[1:] + train[:1]},
                "test": source[800:], "panels": [
                    {"name": f"panel_{p}", "members": [
                        {"canonical": f"{p}:{i}", "split": "train" if i < 20 else "test"}
                        for i in range(40)]} for p in (1, 2, 3)]}
        fits = list(fit_plan(bank, False))
        global_fits = {(n, seed): (x, tests) for condition, n, seed, x, tests in fits if condition == "global"}
        self.assertEqual(len(global_fits), 7)
        self.assertEqual(global_fits[800, 1][0], train)
        for seed in (1, 2, 3):
            small, test = global_fits[80, seed]
            medium, regions = global_fits[300, seed]
            self.assertEqual((len(small), len(medium)), (80, 300))
            self.assertEqual(small, medium[:80])
            self.assertEqual(test["global"], regions["global"])
            self.assertTrue(set(medium).isdisjoint(test["global"]))
        condition, budget, seed, x, tests = fits[-1]
        self.assertEqual((condition, budget, seed, len(set(x))), ("allocated", 300, 1, 300))
        self.assertEqual(x[:240], train[:240])
        self.assertEqual(tests, {k: v for k, v in global_fits[300, 1][1].items() if k != "global"})
        self.assertTrue(all(set(x).isdisjoint(ids) and len(ids) == 20 for ids in tests.values()))
        smoke = list(fit_plan(bank, True))
        self.assertEqual(smoke, [("global", 80, 1, train[:80], {"global": source[800:820]})])

    def test_panel_selection_and_unordered_cliffs(self):
        # Two separated homologous series, including long chains with folded bit collisions.
        keys = ["C" * n for n in range(7, 16)] + ["N" + "C" * n + "N" for n in range(7, 16)]
        panels, _, _ = choose_panels(keys, np.random.default_rng(42), panel_size=4, train_size=2)
        self.assertTrue(panels)
        assigned = [m["canonical"] for p in panels for m in p["members"]]
        self.assertEqual(len(assigned), len(set(assigned)))
        for panel in panels:
            self.assertEqual(panel["center"], panel["members"][0]["canonical"])
            self.assertEqual(sum(m["split"] == "train" for m in panel["members"]), 2)
            self.assertTrue(all(m["center_similarity"] >= .50 for m in panel["members"]))
        pairs = list(high_similarity_pairs(keys))
        self.assertTrue(pairs)
        self.assertTrue(all(a < b and s >= .8 for a, b, s in pairs))
        self.assertEqual(len({(a, b) for a, b, _ in pairs}), len(pairs))
        report = cliff_counts([{"left": "a", "right": "b", "gap": .20},
                               {"left": "b", "right": "c", "gap": None},
                               {"left": "a", "right": "c", "gap": .19}])
        self.assertEqual((report["cliff_fraction"], report["cliff_molecules"], report["largest_gap"]), (.5, 2, .20))
        self.assertEqual(cliff_counts([])["coverage"], "insufficient_pair_coverage")

    def test_midrank_predictions_and_canonical_ties(self):
        x = torch.tensor([[2., 1.], [2., 1.]], dtype=torch.float64)
        pred, names, sims = nearest(["b", "a"], x, x.new_tensor([.8, .2]), x[:1])
        self.assertEqual((pred, names), ([.2], ["a"]))
        self.assertAlmostEqual(sims[0], 1.)
        rows = [dict(canonical=key, score=y, gp=p, nn=p, training_mean=.5,
                     gp_lower90=0., gp_upper90=1.) for key, y, p in
                zip("abcd", (0., 0., .5, 1.), (0., .2, .5, .9))]
        self.assertAlmostEqual(metrics(rows, "gp", shortlist=False)["spearman"], .9486832980505139)
        many = [dict(rows[0], canonical=f"{i:02}", score=i / 11, gp=.5, nn=.5) for i in range(11, -1, -1)]
        result = metrics(many, "gp", shortlist=True)
        self.assertEqual(result["top10_ids"], [f"{i:02}" for i in range(10)])
        self.assertEqual(result["undefined_spearman"], "constant_prediction")
        self.assertEqual(result["coverage90"], 1.)

    def test_cache_counts_failed_zero_and_cache_hits(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Labels(Path(folder) / "labels.sqlite3")
            try:
                parts = {"CC": "global_train", "CCC": "global_test"}
                with patch("offline.new_oracle"), patch(
                        "offline.scalar_oracle", side_effect=[0., ValueError("fixture failure"), .5]) as calls:
                    self.assertEqual(cache.score("albuterol_similarity", list(parts), parts, "smoke", {}),
                                     {"CC": 0.})
                    self.assertEqual(cache.score("albuterol_similarity", list(parts), parts, "main", {}),
                                     {"CC": 0., "CCC": .5})
                    self.assertEqual(calls.call_count, 3)
                self.assertEqual([r["status"] for r in cache.db.execute("SELECT status FROM events ORDER BY id")],
                                 ["scored", "failed", "cache_hit", "scored"])
            finally:
                cache.db.close()

    def test_report_from_saved_prediction_shape(self):
        task = "albuterol_similarity"
        predictions = []
        for condition, population, nearby in (("global", "global", 0), ("global", "panel_1", 0),
                                              ("allocated", "panel_1", 20)):
            for i, score in enumerate((.1, .2, .4)):
                predictions.append(dict(
                    task=task, fit_id=condition, population=population, condition=condition,
                    fit_status="fit", fit_seed=1, training_size=300, training_evaluable=300,
                    global_train_evaluable=300 - nearby, local_train_evaluable=nearby,
                    canonical=f"id{i}", score=score, gp=score if nearby else 1 - score, nn=score,
                    training_mean=.25, gp_lower90=0., gp_upper90=1.))
        rows = score_metrics(predictions)
        bank = {"panels": [1], "candidate_centers": ["x"],
                "panel_selection_rounds": [{"centers_with_enough_neighbors": 1, "max_available_neighbors": 39}]}
        table = region_and_cliff_table([row for row in rows if row["population"] != "global"], [], bank)
        self.assertEqual(len(table), 1)
        self.assertTrue(table[0]["budget_300_comparable"])
        self.assertEqual(table[0]["gp_allocated_minus_global_spearman"], 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "heldout_spearman.png"
            figure(aggregate_global([row for row in rows if row["population"] == "global"]), path)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_guidance_summary_uses_saved_endpoint_similarity(self):
        anchors = {"I": {"raw": "CCO"}, "C": None}
        native = runtime.endpoint(selfies.encoder("CCO"), "CCO", anchors)
        flat = runtime.endpoint(selfies.encoder("CCN"), "CCN", anchors)
        pair = {f"{arm}_{key}": value for arm, endpoint in (("native", native), ("flat", flat))
                for key, value in endpoint.items()}
        pair.update(valid_pair=True, canonical_different=True, comparable_pair=True,
                    native_logei_status="finite", flat_logei_status="finite", native_minus_flat_logei=.3)
        audit = dict(task="drd2_docking", seed=1, status="complete", checkpoint_evaluation=40,
                     oracle_calls=0, anchor_weight=.98, matched_start_clones=True,
                     matched_rng_states_and_innovations=True, pairs=[pair],
                     native={"ess_over_64_by_level_and_start": [[.5]]},
                     flat={"ess_over_64_by_level_and_start": [[1.]]})
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_json(output / "status.json", {"status": "complete"})
            write_json(output / "paired.json", audit)
            result = summarize_guidance(output)
        self.assertEqual(result["native_median_anchor_similarity"], 1.)
        self.assertEqual(result["flat_median_anchor_similarity"], flat["s_I"])
        self.assertLess(flat["s_I"], 1.)
        self.assertEqual(result["flat_mean_ess_over_64"], 1.)


@unittest.skipUnless(os.environ.get("AFGG_ROOT"), "Set AFGG_ROOT for native-reference checks")
class ReferenceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = offline_reference(os.environ["AFGG_ROOT"])

    def test_native_count_features_and_posterior(self):
        with runtime.native._double_precision_defaults():
            from afgg.d_af import EIWrapper

        smiles = ["CCO", "CCCO", "CCN", "c1ccccc1", "CC(C)O", "CCOC"]
        structures = [selfies.encoder(raw) for raw in smiles]
        x, raw = self.ref.process.selfies_list_to_fingerprint_tensors(structures)
        manual = np.zeros((len(smiles), 2048))
        for i, raw_smi in enumerate(smiles):
            sparse = rdMolDescriptors.GetMorganFingerprint(molecule(raw_smi), radius=3, useCounts=True)
            for index, count in sparse.GetNonzeroElements().items():
                manual[i, index % 2048] += count
        torch.testing.assert_close(x, torch.from_numpy(manual), rtol=0, atol=0)
        ref = SimpleNamespace(process=self.ref.process, fit_gp=self.ref.fit_gp,
                              device=self.ref.device, acquisition=EIWrapper)
        y = [.2, .6, .1, .9]
        solver = runtime.Recorder(runtime.forbidden_oracle, raw[:4], y, reference=ref,
                                  initial_selfies=structures[:4], initial_latents=torch.zeros(4, 1))
        torch.testing.assert_close(x[:4], solver._features, rtol=0, atol=0)
        model = fit_gp(self.ref, x[:4], x.new_tensor(y), 1)
        means, _, _ = gp_predictions(model, x[4:])
        seed_python_numpy_and_torch(1)
        native_model, _ = runtime.fit(ref, solver._features, solver._y)
        expected = [solver._prediction(native_model, row.unsqueeze(0), None, max(y))["mean"] for row in x[4:]]
        np.testing.assert_allclose(means, expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(native_model.likelihood.noise_covar.raw_noise_constraint.lower_bound.item(), 1e-4)

    def test_processor_substitution_and_identity_exclusions(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "structures.csv"
            source.write_text("smile,selfie,unused_score\nCC,[C][C],unread\nCC,[C][C],unread\n"
                              "CCC,[C],unread\nCCN,[nop],unread\n", encoding="utf-8")
            native_process = self.ref.process.selfies_list_to_fingerprint_tensors

            def simulated_fallback(structures):
                features, raw = native_process(structures)
                raw[-1] = "Cc1ccccc1"
                return features, raw

            process = SimpleNamespace(selfies_list_to_fingerprint_tensors=simulated_fallback)
            pool, exclusions = eligible_pool(source, process)
            self.assertEqual([row["canonical"] for row in pool], ["CC"])
            self.assertEqual([row["reason"] for row in exclusions],
                             ["duplicate_canonical_identity", "canonical_identity_changed", "processor_substitution"])

    def test_actual_reference_bridge_matches_draws_and_flat_ess(self):
        from afgg.seqflow_rollout import vp_guided_rollout

        class FixtureFlow:
            def decode(self, x, max_batch):
                tokens = (x[..., 0] > 0).long()
                return tokens, torch.nn.functional.one_hot(tokens, 2)

        ref = SimpleNamespace(flow=FixtureFlow(), rollout=vp_guided_rollout)
        torch.manual_seed(7)
        starts = torch.randn(10, 3, 2)
        native, flat = matched_bridge(ref, starts, lambda tokens: tokens.sum(1).double())
        self.assertEqual(len(flat[2]["draws"]), 20)
        self.assertEqual(native[2]["draws"], flat[2]["draws"])
        self.assertEqual(flat[2]["ess_over_64_by_level_and_start"], [[1.] * 10] * 10)
        self.assertLess(np.mean(native[2]["ess_over_64_by_level_and_start"]), 1.)


if __name__ == "__main__":
    unittest.main()
