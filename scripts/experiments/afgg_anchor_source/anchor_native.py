"""Restore the regional native GP and reuse its controlled proposal and fit paths."""

import hashlib
from pathlib import Path

import numpy as np
import torch

import pilot_runtime as runtime
from pilot_data import chemical, digest_json, io_path, stable_seed

from anchor_archive import WEIGHT, require


def native_code_hashes():
    package = Path(runtime.native.__file__).resolve().parents[1]
    pilot = Path(runtime.__file__).resolve().parent
    regional = {name: pilot / name for name in ("run_pilot.py", "pilot_data.py", "pilot_runtime.py", "pilot_analysis.py")}
    package_files = {name: package / name for name in (
        "solvers/afgg_seqflow.py", "experiments/run.py", "benchmarks/load_problems.py",
        "evaluation/stall_analysis.py", "evaluation/molecular_metrics.py",
        "utils/logging/candidate_diagnostics.py",
    )}
    # Git on Windows can check out historical Python files with CRLF.
    return {name: hashlib.sha256(io_path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name, path in (regional | package_files).items()}


class NativeReplay:
    def __init__(self, case, device):
        self.case = case
        self.capture = capture = case["capture"]
        state = case["state"]
        code = native_code_hashes()
        recorded_code = case["settings"]["code_hashes"]
        for key in ("solvers/afgg_seqflow.py", "pilot_runtime.py", "utils/logging/candidate_diagnostics.py"):
            require(recorded_code[key] == code[key], f"Regional native implementation digest differs: {key}")
        with runtime.preserve_rng_state():
            runtime.seed_python_numpy_and_torch(case["seed"])
            self.ref = ref = runtime.reference(device)
        self.s = s = runtime.Recorder.__new__(runtime.Recorder)
        s.reference, s.black_box = ref, runtime.forbidden_oracle
        s._features, s._y = state["features"].to(ref.device), state["scores"]
        s._seen, s._generated = set(state["seen"]), set(state["generated"])
        s._initial_size = capture["configuration"]["n_initial"]
        s._best = [max(s._y[:s._initial_size])] + np.maximum.accumulate(s._y)[s._initial_size:].tolist()
        s.observed_structures = capture["prefix_selfies"]
        s._anchors = [runtime.native.Anchor(a["raw"], a["score"], z.to(ref.device),
                                            a["weight"], a["successes"], a["failures"])
                      for a, z in zip(capture["live_anchors"], state["latents"], strict=True)]
        current = s.get_run_configuration()
        self.differences = runtime.native_provenance(current, capture["configuration"])
        self.configuration = current
        self.code_hashes = code
        with runtime.native._double_precision_defaults():
            self.model = model = ref.fit_gp.__self__._build_model(s._features, s._features.new_tensor(s._y))
            model.load_state_dict(state["gp_state"], strict=True)
            model.eval()
            self.acquisition = ref.acquisition(model, ref.device, max(s._y))
        self.source_readouts = self.verify_model()

    @torch.no_grad()
    def verify_model(self):
        s, model, ref = self.s, self.model, self.ref
        capture, bank = self.capture, self.case["bank"]
        require(float(self.acquisition.best_f) == capture["b_t"], "Restored acquisition threshold differs")
        torch.testing.assert_close(model.train_inputs[0], s._features, rtol=0, atol=0)
        targets = model.outcome_transform.untransform(model.train_targets.unsqueeze(-1))[0].flatten()
        torch.testing.assert_close(targets, targets.new_tensor(s._y), rtol=1e-12, atol=1e-12)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), self.case["state"]["gp_state"][name], rtol=0, atol=0)
        with runtime.preserve_rng_state():
            prefix_x, prefix_raw = ref.process.selfies_list_to_fingerprint_tensors(capture["prefix_selfies"])
            torch.testing.assert_close(prefix_x, s._features, rtol=0, atol=0)
            require([chemical(raw)[0] for raw in prefix_raw] == capture["prefix_canonical"], "Native prefix decoding differs")
            raw_rows = bank["raw"]
            candidate_x, raw = ref.process.selfies_list_to_fingerprint_tensors([row["raw_selfies"] for row in raw_rows])
            torch.testing.assert_close(candidate_x.cpu(), self.case["tensors"]["features"], rtol=0, atol=0)
            require(list(raw) == [row["oracle_input"] for row in raw_rows], "Native bank decoding differs")
            restored = self.acquisition(candidate_x).flatten()
            # GPU/CPU linear algebra can differ slightly at very small variances.
            finite = [j for j, row in enumerate(raw_rows) if row["log_ei_status"] == "finite"]
            expected = restored.new_tensor([raw_rows[j]["log_ei"] for j in finite])
            torch.testing.assert_close(restored[finite], expected, rtol=1e-5, atol=1e-7)
            source_readouts = {}
            for name in ("I", "C"):
                source = capture[name]
                if source:
                    anchor = s._anchors[source["slot"]]
                    decoded, = runtime.direct_decode(s, anchor.latent.unsqueeze(0), capture)
                    # The archived proposal source is the anchor's latent and
                    # slot. Direct readout can differ from its assayed molecule.
                    source_readouts[name] = {"anchor_id": source["anchor_id"], "slot": source["slot"],
                                             "latent_sha256": hashlib.sha256(anchor.latent.cpu().numpy().tobytes()).hexdigest(),
                                             "direct_decode_canonical": decoded["canonical"], "valid": decoded["valid"],
                                             "direct_decode_matches_anchor": decoded["canonical"] == source["canonical"]}
        from afgg.seqflow_rollout import a_schedule

        config = capture["configuration"]
        grid = a_schedule(config["bridge_levels"] - 1, config["rho_min"], config["rho_max"])
        require(digest_json(grid) == digest_json(bank["work"]["grid"]), "Native bridge grid differs from master bank")
        return source_readouts

    def draw(self, source, position, draw_id, stream):
        steps = self.capture["configuration"]["bridge_levels"] - 1
        row = runtime.source_row(self.capture[source], draw_id, position, WEIGHT, stream=stream, source_region=source)
        row.update(bridge_steps=steps, experiment="anchor_source_extension")
        rows, features, latents, work = runtime.controlled(
            self.s, self.model, self.acquisition, self.capture, [row], stream=stream, steps=steps, decode_start=False)
        return rows[0], {"features": features, "latents": latents}, work

    def predictor(self, bank_features):
        x = bank_features.to(self.ref.device)
        s, ref = self.s, self.ref
        case_info = (self.case["diagnostic_seed"], self.case["task"], self.case["seed"], self.capture["checkpoint_evaluation"])

        def predict(observed, remaining, depth, fit_done):
            with runtime.preserve_rng_state():
                runtime.seed_python_numpy_and_torch(stable_seed(*case_info, "branch_fit", depth))
                ids, scores = zip(*observed, strict=True)
                model, acq = runtime.fit(ref, torch.cat([s._features, x[list(ids)]]), s._y + list(scores))
                fit_done()
                with torch.no_grad():
                    query = x[[row["feature_index"] for row in remaining]]
                    log_ei = acq(query).flatten().tolist()
                    posterior = model.posterior(query, observation_noise=False)
                    return list(zip(log_ei, posterior.mean.flatten().tolist(),
                                    posterior.variance.sqrt().flatten().tolist(), strict=True))

        return predict
