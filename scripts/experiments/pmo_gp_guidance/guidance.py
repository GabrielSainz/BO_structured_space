"""Audit one restored incumbent checkpoint with paired native and flat SNIS."""

import hashlib
import inspect
import math
import statistics
from unittest.mock import patch

import numpy as np
import torch
from poli.core.util.seeding import seed_python_numpy_and_torch

from hdbo_benchmark.evaluation.metric_io import digest_json, io_path, read_json, write_json
from hdbo_benchmark.solvers import afgg_seqflow as native

import pilot_runtime as runtime
from pilot_data import csv_rows, sha, stable_seed


WEIGHT = .98
STEPS = native.BRIDGE_LEVELS - 1
SAMPLES = native.SNIS_SAMPLES


def tensor_digest(tensor):
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def rng_digest():
    python, numpy, cpu, cuda = runtime.rng_state()
    return digest_json([python, numpy[0], numpy[1].tolist(), *numpy[2:],
                        tensor_digest(cpu), [tensor_digest(st) for st in cuda] if cuda is not None else None])


class BridgeRandomDraws:
    """Observe the reference module's Gaussian draws without changing the functions."""

    def __init__(self):
        self.records = []

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *args, **kwargs):
        return self.record("randn", torch.randn(*args, **kwargs))

    def randn_like(self, *args, **kwargs):
        return self.record("randn_like", torch.randn_like(*args, **kwargs))

    def multinomial(self, *args, **kwargs):
        raise AssertionError("The installed mean bridge unexpectedly requested resampling")

    def record(self, name, result):
        self.records.append({"draw": name, "shape": list(result.shape), "dtype": str(result.dtype),
                             "sha256": tensor_digest(result)})
        return result


def bridge(ref, starts, inner_logei, *, flat):
    module = inspect.getmodule(ref.rollout)
    if module is None or module.__name__ != "afgg.seqflow_rollout":
        raise ValueError("Expected the installed AFGG SeqFlow rollout")
    native_weights = module.snis_weights
    random_draws = BridgeRandomDraws()
    per_start_ess, nonfinite_tilts = [], []

    def log_tilt(tokens):
        if flat:
            return torch.zeros(len(tokens), dtype=torch.float64, device=starts.device)
        return inner_logei(tokens)

    def weight_tap(tilts, gamma):
        if gamma != native.TEMPERATURE or tilts.shape != (SAMPLES, len(starts)):
            raise ValueError("Unexpected temperature or inner weighting shape")
        weights = native_weights(tilts, gamma)
        sanitized = torch.nan_to_num(tilts, nan=float("-inf"), neginf=float("-inf"))
        expected = torch.softmax(native.TEMPERATURE * sanitized, dim=0)
        torch.testing.assert_close(weights, expected, rtol=0, atol=0, equal_nan=True)
        if flat and not torch.equal(weights, torch.full_like(weights, 1 / SAMPLES)):
            raise AssertionError("Flat bridge weights are nonuniform")
        ess = 1 / (SAMPLES * weights.square().sum(dim=0))
        per_start_ess.append(ess.detach().cpu().tolist())
        nonfinite_tilts.append(int((~tilts.isfinite()).sum()))
        return weights

    before_rng = rng_digest()
    with patch.object(module, "torch", random_draws), patch.object(module, "snis_weights", weight_tap):
        endpoints, logits, stats = ref.rollout(
            ref.flow, starts, n_steps=STEPS, n_samples=SAMPLES,
            a_min=native.RHO_MIN, a_max=native.RHO_MAX, log_tilt_fn=log_tilt,
            gamma_fn=lambda _: native.TEMPERATURE, update="mean", renorm=True,
            decode_max_batch=native.DECODE_CHUNK, q=1)
    after_rng = rng_digest()
    if ([r["draw"] for r in random_draws.records] != ["randn", "randn_like"] * STEPS
            or len(per_start_ess) != STEPS):
        raise AssertionError("Unexpected number or order of reference bridge draws")
    for level, aggregate in zip(per_start_ess, stats["ess"], strict=True):
        expected = float(np.mean(level))
        if not (math.isnan(expected) and math.isnan(aggregate)
                or math.isclose(expected, aggregate / SAMPLES, rel_tol=1e-12)):
            raise AssertionError("Native ESS aggregate does not match the recorded per-start weights")
    if flat and any(value != 1 for level in per_start_ess for value in level):
        raise AssertionError("Flat normalized ESS must be exactly one")
    return endpoints, logits, {
        "rng_before": before_rng, "rng_after": after_rng, "draws": random_draws.records,
        "ess_over_64_by_level_and_start": per_start_ess,
        "native_api_ess_by_level_mean_across_starts_unnormalized": stats["ess"],
        "nonfinite_inner_log_tilts_by_level": nonfinite_tilts,
    }


def matched_bridge(ref, starts, inner_logei):
    frozen_rng = runtime.rng_state()
    left, right = starts.clone(), starts.clone()
    if left.data_ptr() == right.data_ptr() or not torch.equal(left, right) or not torch.equal(left, starts):
        raise AssertionError("Bridge starts are not identical independent clones")
    native_run = bridge(ref, left, inner_logei, flat=False)
    runtime.set_rng(frozen_rng)
    flat_run = bridge(ref, right, inner_logei, flat=True)
    left_audit, right_audit = native_run[2], flat_run[2]
    for field in ("rng_before", "rng_after", "draws"):
        if left_audit[field] != right_audit[field]:
            raise AssertionError(f"Unmatched bridge randomness: {field}")
    if not torch.equal(left, starts) or not torch.equal(right, starts):
        raise AssertionError("Rollout modified a shared starting latent")
    return native_run, flat_run


@torch.no_grad()
def checkpoint(manifest_path, selector, task, device):
    manifest = read_json(manifest_path)
    if (manifest["task"], manifest["seed"]) != (task, 1):
        raise ValueError("Checkpoint manifest must match the requested task and seed 1")
    entry = manifest["runs"].get(selector)
    if not entry or entry["capture"] != "captured" or entry["settings"]["mode"] != "replay":
        raise ValueError(f"No captured first-stall replay for {task} seed 1 in {selector}")
    folder = (manifest_path.parent / entry["folder"]).resolve()
    if not folder.is_relative_to(manifest_path.parent.resolve()):
        raise ValueError("Checkpoint folder is outside its manifest directory")
    capture_path = folder / "capture.json"
    snapshot_path = folder / "snapshot.pt"
    capture = read_json(capture_path)
    if (capture["status"] != "captured" or capture["mode"] != "replay"
            or digest_json(capture["configuration"]) != capture["configuration_sha256"]):
        raise ValueError("Capture metadata is inconsistent")
    if sha(snapshot_path) != capture["snapshot_sha256"]:
        raise ValueError("Snapshot digest mismatch")
    ref = runtime.reference(device)
    recorded = entry["settings"]["runtime"]
    material = ("checkpoint_sha256", "reference_sha256", "nfbo_flow_sha256")
    for key in material:
        if ref.provenance[key] != recorded[key] or recorded[key] != capture["configuration"][key]:
            raise ValueError(f"Restoration assets disagree with the capture: {key}")
    solver, model, acquisition, _ = runtime.restore(folder, capture, ref)
    state = runtime.load_tensors(snapshot_path, rng=True)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value.cpu(), state["gp_state"][name], rtol=0, atol=0)
    torch.testing.assert_close(model.train_inputs[0], solver._features, rtol=0, atol=0)
    targets = model.outcome_transform.untransform(model.train_targets.unsqueeze(-1))[0].flatten()
    torch.testing.assert_close(targets, targets.new_tensor(solver._y), rtol=1e-12, atol=1e-12)
    t = capture["checkpoint_evaluation"]
    incumbent = capture["I"]
    if (incumbent is None or len(solver._y) != t or
            runtime.first_stall(np.maximum.accumulate(solver._y), runtime.MIN_ASSAYS) != t):
        raise ValueError("Snapshot is missing the incumbent or does not end at the first stall")
    anchor = solver._anchors[incumbent["slot"]]
    j = incumbent["evaluation"] - 1
    key = runtime.chemical(anchor.smiles)[0]
    threshold = max(solver._y)
    if not (threshold == capture["b_t"] == acquisition.best_f == anchor.score == solver._y[j] == incumbent["score"]
            and key == incumbent["canonical"] == capture["stall_incumbent_identity"]
            == capture["prefix_canonical"][j] and anchor.smiles == capture["prefix_raw"][j]
            and incumbent["evaluation"] == capture["stall_incumbent_evaluation"]
            and incumbent["anchor_id"] == digest_json([task, 1, t, key, j + 1])[:20]):
        raise ValueError("Acquisition threshold, center identity or observation index disagrees with capture")
    torch.testing.assert_close(anchor.latent.cpu(), state["latents"][incumbent["slot"]], rtol=0, atol=0)
    pair = {"I": incumbent, "C": None}
    anchor_decode = runtime.direct_decode(solver, anchor.latent.unsqueeze(0), pair)[0]
    if not anchor_decode["valid"] or anchor_decode["canonical"] != key:
        raise ValueError(f"Original anchor latent decoded as {anchor_decode['canonical']}, expected {key}")
    prefix_x, prefix_raw = ref.process.selfies_list_to_fingerprint_tensors(capture["prefix_selfies"])
    torch.testing.assert_close(prefix_x, solver._features, rtol=0, atol=0)
    if [runtime.chemical(raw)[0] for raw in prefix_raw] != capture["prefix_canonical"]:
        raise ValueError("Restored prefix canonical identities differ from the capture")
    check = {
        "task": task, "seed": 1, "selector": selector, "checkpoint_evaluation": t, "threshold": threshold,
        "center": key, "center_evaluation": j + 1, "anchor_decode": anchor_decode,
        "anchor_latent_sha256": tensor_digest(anchor.latent), "gp_training_count": len(solver._y),
        "gp_training_features_sha256": tensor_digest(solver._features), "gp_state_verified": True,
        "gp_noise_standardized": model.likelihood.noise.item(),
        "manifest_sha256": sha(manifest_path), "capture_sha256": sha(capture_path),
        "snapshot_sha256": capture["snapshot_sha256"], "runtime": ref.provenance,
        "runtime_differences": {key: {"recorded": recorded[key], "active": ref.provenance[key]}
                                for key in recorded if key in ref.provenance and recorded[key] != ref.provenance[key]},
        "oracle_calls": 0, "gp_refits": 0, "bo_steps": 0,
    }
    return solver, acquisition, anchor, pair, check


def finite_status(value):
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return "finite"


@torch.no_grad()
def run_guidance(run, manifest, selector, task, device, diagnostic_seed, *, verify_only=False):
    output = run / "guidance" / task
    status_path = output / ("checkpoint_status.json" if verify_only else "status.json")
    write_json(status_path, {"status": "in_progress", "task": task, "seed": 1, "oracle_calls": 0})
    try:
        solver, acq, anchor, pair, check = checkpoint(manifest, selector, task, device)
        if verify_only:
            write_json(status_path, {"status": "verified", **check})
            return
        ref = solver.reference
        module = inspect.getmodule(ref.rollout)
        stream = stable_seed(diagnostic_seed, task, 1, check["checkpoint_evaluation"],
                             pair["I"]["anchor_id"], "paired_logei")
        seed_python_numpy_and_torch(stream)
        prior = ref.flow.sample_prior(native.POOL_SIZE)
        starts = runtime.mix_starts(prior, [anchor.latent] * len(prior), [WEIGHT] * len(prior))
        initial = runtime.direct_decode(solver, starts, pair)

        def inner_logei(tokens):
            _, features, _ = solver._features_for_tokens(tokens)
            return torch.cat([acq(x).reshape(-1) for x in features.split(native.ACQ_CHUNK)])

        native_arm, flat_arm = matched_bridge(ref, starts, inner_logei)
        rows = [{"pair": i + 1, "stream_seed": stream, "start_tensor_sha256": tensor_digest(starts[i]),
                 **{f"start_{k}": v for k, v in start.items()}} for i, start in enumerate(initial)]
        for arm, (_, logits, audit) in (("native", native_arm), ("flat", flat_arm)):
            structures, features, raws = solver._features_for_tokens(logits.argmax(dim=-1))
            logei = acq(features).reshape(-1).tolist()
            ess = np.asarray(audit["ess_over_64_by_level_and_start"])
            for i, (row, structure, raw, value) in enumerate(zip(rows, structures, raws, logei, strict=True)):
                outcome = runtime.endpoint(structure, raw, pair)
                row.update({f"{arm}_{key}": val for key, val in outcome.items()})
                row.update({f"{arm}_logei": value, f"{arm}_logei_status": finite_status(value),
                            f"{arm}_ess_over_64": float(ess[:, i].mean()),
                            f"{arm}_finite_ess_levels": int(np.isfinite(ess[:, i]).sum())})
        for row in rows:
            valid = row["native_valid"] and row["flat_valid"]
            finite = row["native_logei_status"] == row["flat_logei_status"] == "finite"
            row["valid_pair"] = valid
            row["canonical_different"] = row["native_canonical"] != row["flat_canonical"] if valid else None
            row["comparable_pair"] = valid and finite
            row["native_minus_flat_logei"] = row["native_logei"] - row["flat_logei"] if valid and finite else None
        runtime.save_tensors(output / "latents.pt", {
            "prior": prior.cpu(), "starts": starts.cpu(), "anchor": anchor.latent.cpu(),
            "native_endpoints": native_arm[0].cpu(), "flat_endpoints": flat_arm[0].cpu()})
        audit = {"status": "complete", **check, "anchor_weight": WEIGHT, "diagnostic_seed": diagnostic_seed,
                 "stream_seed": stream, "bridge_steps": STEPS, "candidates": len(starts), "inner_draws": SAMPLES,
                 "grid": module.a_schedule(STEPS, native.RHO_MIN, native.RHO_MAX),
                 "weighting": "softmax(gamma * log_tilt, dim=0); native gamma=2; flat log_tilt=0; "
                              "native sanitizes NaN and masks negative infinity",
                 "update": "mean", "renormalized": True, "matched_start_clones": True,
                 "matched_rng_states_and_innovations": True,
                 "native": native_arm[2], "flat": flat_arm[2], "pairs": rows}
        write_json(output / "paired.json", audit)
        csv_rows(output / "paired.csv", read_json(output / "paired.json")["pairs"])
        write_json(status_path, {"status": "complete", **check})
    except Exception as exc:
        write_json(status_path, {"status": "unavailable", "task": task, "seed": 1, "oracle_calls": 0,
                                 "reason": f"{type(exc).__name__}: {exc}"})
        raise


def summarize_guidance(output):
    status = read_json(output / "status.json")
    if status["status"] != "complete":
        return {key: status.get(key) for key in ("task", "seed", "status", "reason", "oracle_calls")}
    audit = read_json(output / "paired.json")
    pairs = audit["pairs"]
    diffs = [r["native_minus_flat_logei"] for r in pairs if r["comparable_pair"]]
    row = {key: audit[key] for key in ("task", "seed", "status", "checkpoint_evaluation", "oracle_calls",
                                       "anchor_weight", "matched_start_clones", "matched_rng_states_and_innovations")}
    row.update(n_pairs=len(pairs), valid_pairs=sum(p["valid_pair"] for p in pairs), comparable_pairs=len(diffs),
               median_native_minus_flat_logei=statistics.median(diffs) if diffs else None,
               wins=sum(d > 0 for d in diffs), ties=sum(d == 0 for d in diffs), losses=sum(d < 0 for d in diffs),
               canonical_different_pairs=sum(p["canonical_different"] is True for p in pairs))
    for arm in ("native", "flat"):
        sims = [p[f"{arm}_similarity_to_I"] for p in pairs
                if p[f"{arm}_valid"] and p[f"{arm}_similarity_to_I"] is not None]
        ess = [value for level in audit[arm]["ess_over_64_by_level_and_start"]
               for value in level if value is not None]
        row.update({f"{arm}_median_anchor_similarity": statistics.median(sims) if sims else None,
                    f"{arm}_valid_anchor_similarities": len(sims),
                    f"{arm}_mean_ess_over_64": statistics.mean(ess) if ess else None,
                    f"{arm}_finite_ess": len(ess),
                    f"{arm}_nonfinite_logei": sum(p[f"{arm}_logei_status"] != "finite" for p in pairs)})
    return row
