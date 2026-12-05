"""Use the native AFGG solver for replay and the reference for controlled starts."""

import importlib.metadata
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from poli.core.util.seeding import seed_python_numpy_and_torch
from hdbo_benchmark.evaluation.metric_io import digest_json, io_path, read_json, write_json
from hdbo_benchmark.evaluation.stall_analysis import MIN_ASSAYS, first_stall, similarity
from hdbo_benchmark.solvers import afgg_seqflow as native
from hdbo_benchmark.utils.logging.candidate_diagnostics import preserve_rng_state

from pilot_data import SOLVER, atomic_file, centers, chemical, prefix_context, raw_decode, sha, stable_seed


class Divergence(RuntimeError):
    def __init__(self, step, field, expected, actual):
        self.details = {"evaluation": step, "field": field, "expected": expected, "actual": actual}
        super().__init__(f"Replay differs at evaluation {step} ({field})")


def verify(step, field, expected, actual):
    if actual != expected:
        raise Divergence(step, field, expected, actual)


def forbidden_oracle(_):
    raise AssertionError("This stage has no oracle access")


class Recorder(native.AFGGSeqFlow):
    """Native step with a passive tap on the endpoint readout when auditing."""

    def _features_for_tokens(self, tokens):
        result = super()._features_for_tokens(tokens)
        if getattr(self, "tap", False):
            self.raw_selfies = list(result[0])
        return result


def asset_paths():
    root = os.environ.get("AFGG_ROOT")
    nfbo = os.environ.get("NFBO_ROOT")
    if not root or not nfbo:
        raise FileNotFoundError("Set AFGG_ROOT and NFBO_ROOT to existing reference checkouts")
    root, nfbo = Path(root).resolve(), Path(nfbo).resolve()
    ckpt = Path(os.environ.get("AFGG_SEQFLOW_CKPT") or nfbo / "model_weight/seqflow_1.27M_3.pt").resolve()
    return root, nfbo, ckpt


def reference(device):
    root, nfbo, checkpoint = asset_paths()
    return native.SeqFlowReference(root, nfbo, checkpoint, device)


def native_provenance(config, recorded):
    # A cross-device/version replay is tested against every archived input and GP
    # row. Content differences would change the experiment before that test.
    platform = {"versions", "python", "device", "cuda_version", "gpu"}
    for key in sorted((recorded.keys() & config.keys()) - platform):
        verify(0, key, recorded[key], config[key])
    return {key: {"archived": recorded[key], "current": config.get(key)}
            for key in sorted(platform & recorded.keys()) if recorded[key] != config.get(key)}


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def save_tensors(path, payload):
    with atomic_file(path, "wb") as stream:
        torch.save(payload, stream)


def load_tensors(path, *, rng=False):
    # RNG snapshots include Python/NumPy state and are only read back from the
    # pilot's trusted output directory. External archives use allow_pickle=False.
    with io_path(path).open("rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=not rng)


def fit(ref, x, scores):
    with native._double_precision_defaults():
        model = ref.fit_gp(x, x.new_tensor(scores)).eval()
        acquisition = ref.acquisition(model, ref.device, max(scores))
    return model, acquisition


def oracle_provenance(task):
    if task == "drd2_docking" and not Path("oracle/drd2_current.pkl").is_file():
        raise FileNotFoundError("Cached DRD2 classifier required at oracle/drd2_current.pkl (run from ROTLSC)")
    versions = {name: importlib.metadata.version(name) for name in ("PyTDC", "poli-core", "rdkit", "scikit-learn")}
    impl = Path(importlib.metadata.distribution("PyTDC").locate_file("tdc/chem_utils/oracle/oracle.py"))
    provenance = {"task": task, "representation": "SMILES", "direction": "maximize",
                  "versions": versions, "tdc_oracle_sha256": sha(impl)}
    if task == "drd2_docking":
        provenance["classifier_sha256"] = sha(Path("oracle/drd2_current.pkl"))
    return provenance


def new_oracle(task, budget):
    """Create the same SMILES objective as load_problem, with no initialization calls."""
    import poli
    from hdbo_benchmark.utils.tdc_compat import (
        ensure_tdc_is_available, expose_tdc_evaluation_errors, patch_broken_tdc_chem_utils,
    )
    ensure_tdc_is_available()
    patch_broken_tdc_chem_utils()
    black_box = poli.create(name=task, string_representation="SMILES").black_box
    expose_tdc_evaluation_errors(black_box)
    black_box.set_evaluation_budget(budget)
    return black_box


def scalar_oracle(oracle, raw):
    score = float(np.asarray(oracle(np.asarray([raw]))).item())
    if not math.isfinite(score):
        raise ValueError(f"Nonfinite objective result for {raw}")
    return score


class PrefixCalls:
    """Durably reserve each prospective assay before making its oracle call."""

    def __init__(self, path, task, limit):
        self.path, self.task, self.limit = path, task, limit
        self.provenance = oracle_provenance(task)
        self.rows = read_json(path) if path.exists() else []
        if len(self.rows) > limit:
            raise ValueError("Prospective call cap is below the attempts already reserved")
        self.oracle = None
        self.hits = 0

    def append_pending(self, raws):
        if len(self.rows) + len(raws) > self.limit:
            raise ValueError("Prospective prefix call cap exhausted")
        self.rows.extend({"raw": raw, "score": None, "status": "reserved"} for raw in raws)
        write_json(self.path, self.rows)

    def finish(self, start, scores):
        for row, score in zip(self.rows[start:], scores, strict=True):
            if not math.isfinite(score):
                raise ValueError("Nonfinite prospective prefix score")
            row.update(score=score, status="scored")
        save_tensors(self.path.with_name(f"prefix_rng_{len(self.rows)}.pt"), rng_state())
        write_json(self.path, self.rows)

    def cached(self, index, raw):
        row = self.rows[index]
        verify(index + 1, "prospective_retry_input", row["raw"], raw)
        if row["status"] != "scored":
            raise RuntimeError(f"Prospective assay {index + 1} has an unresolved reservation")
        self.hits += 1
        return row["score"]

    def initial(self, raws):
        if self.rows:
            scores = [self.cached(i, raw) for i, raw in enumerate(raws)]
            set_rng(load_tensors(self.path.with_name(f"prefix_rng_{len(raws)}.pt"), rng=True))
            return scores
        from hdbo_benchmark.benchmarks.load_problems import load_problem
        self.append_pending(raws)
        try:
            problem = load_problem(self.task, self.limit - len(raws), set_observer=False, initial_smiles=raws)
            scores = np.asarray(problem.data_package.supervised_data[1]).reshape(-1).tolist()
            self.finish(0, scores)
        except Exception as exc:
            self.failure(0, exc)
            raise
        self.oracle = problem.black_box
        return scores

    def failure(self, start, exc):
        for row in self.rows[start:]:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(self.path, self.rows)

    def query(self, index, raw):
        if index < len(self.rows):
            score = self.cached(index, raw)
            set_rng(load_tensors(self.path.with_name(f"prefix_rng_{index + 1}.pt"), rng=True))
            return score
        if self.oracle is None:
            with preserve_rng_state():
                self.oracle = new_oracle(self.task, self.limit - len(self.rows))
        self.append_pending([raw])
        try:
            score = scalar_oracle(self.oracle, raw)
            self.finish(index, [score])
        except Exception as exc:
            self.failure(index, exc)
            raise
        return score


def capture(args, task, seed, folder, archive, archive_info, ref):
    """Step until the first stall, with strict verification before cached score release."""
    n = native.N_INITIAL
    replay = args.capture_mode == "replay"
    t_target = archive_info.get("checkpoint_evaluation") if replay else None
    limit = t_target if replay else args.prefix_call_limit
    if not replay and limit < n:
        raise ValueError(f"Prospective capture needs at least {n} prefix calls")
    initial_raw, initial_selfies, initial_latents = ref.initial_design(seed)
    prefix_raw = list(initial_raw)
    config = ref.provenance
    recorded = archive["status"].get("solver_configuration", {}) if replay else {}
    differences = native_provenance(config, recorded) if replay else {}
    calls, verified = None, 0
    expected_x = None
    if replay:
        verify(0, "initial_size", archive["status"]["initial_history_size"], n)
        history_path = args.input_root / f"{SOLVER}_{task}_{seed}_history.npz"
        with np.load(io_path(history_path), allow_pickle=False) as history:
            expected_x = history["x"][:t_target]
        for j, (raw, structure) in enumerate(zip(initial_raw, initial_selfies, strict=True)):
            expected_structure = archive["structures"][j]
            verify(j + 1, "initial_selfies", expected_structure, structure)
            # Original GuacaMol pairs provide the raw initial SMILES, while the
            # recorded SELFIES provides the independent ordered molecule identity.
            verify(j + 1, "initial_canonical", chemical(raw_decode(expected_structure))[0], chemical(raw)[0])
        initial_scores = archive["scores"][:n]
        verified = n
    else:
        calls = PrefixCalls(folder / "prefix_calls.json", task, limit)
        initial_scores = calls.initial(initial_raw)

    solver = None

    def query(x):
        nonlocal verified
        raw = str(np.asarray(x).item())
        index = len(prefix_raw)
        if replay:
            structure = archive["structures"][index]
            decision = archive["iterations"]["iterations"][index - n]
            verify(index + 1, "archived_selfies_alignment", decision["selected_decoded_structures"][0], structure)
            archived_raw = decision.get("selected_raw_smiles")
            expected_raw = ((archived_raw[0] if isinstance(archived_raw, list) else archived_raw)
                            if archived_raw else raw_decode(structure))
            verify(index + 1, "oracle_input", expected_raw, raw)
            # If present, verify selected-source metadata against the actual tap.
            if decision.get("selected_source_slot") is not None:
                verify(index + 1, "source_slot", decision["selected_source_slot"], solver.last_source)
            score = archive["scores"][index]
            verified += 1
        else:
            score = calls.query(index, raw)
        prefix_raw.append(raw)
        return np.asarray([[score]])

    class CaptureSolver(Recorder):
        def _propose(self, acquisition):
            result = super()._propose(acquisition)
            selected, slots, _, structures, features, *_ = result
            self.last_source = slots[selected] if slots[selected] < len(self._anchors) else None
            if replay:
                index = len(self._y)
                verify(index + 1, "selected_selfies", archive["structures"][index], structures[selected])
                verify(index + 1, "selected_gp_input", True,
                       np.array_equal(expected_x[index], features[selected].detach().cpu().numpy()))
            return result

    try:
        solver = CaptureSolver(query, initial_raw, initial_scores, reference=ref,
                               initial_selfies=initial_selfies, initial_latents=initial_latents)
        if replay:
            for j, features in enumerate(solver._features.detach().cpu().numpy()):
                verify(j + 1, "initial_gp_input", True, np.array_equal(expected_x[j], features))
            native_provenance(solver.get_run_configuration(), recorded)
        t = None
        while len(prefix_raw) < limit:
            solver.step()
            t = first_stall(np.maximum.accumulate(solver._y), MIN_ASSAYS)
            if t is not None:
                break
        if replay:
            verify(len(prefix_raw), "checkpoint_evaluation", t_target, t)
            stall = prefix_context(solver.observed_structures, solver._y, t)
            for field in ("b_t", "stall_incumbent_identity", "stall_incumbent_evaluation"):
                verify(t, field, archive_info[field], stall[field])
    except Divergence as exc:
        exc.details["cached_prefix_scores_released"] = verified
        raise

    accounting = {"cached_archive_scores": verified, "prospective_prefix_attempts": len(calls.rows) if calls else 0,
                  "prospective_prefix_scores": sum(row["status"] == "scored" for row in calls.rows) if calls else 0,
                  "prospective_retry_hits": calls.hits if calls else 0}
    if t is None:
        return {"status": "unavailable", "reason": "no_stall_within_prefix_budget", **accounting}

    anchor_meta = []
    for slot, anchor in enumerate(solver._anchors):
        evaluation = next(j + 1 for j, value in enumerate(zip(prefix_raw, solver._y))
                          if value == (anchor.smiles, anchor.score))
        canonical = chemical(anchor.smiles)[0]
        anchor_meta.append({"raw": anchor.smiles, "canonical": canonical, "score": anchor.score,
                            "evaluation": evaluation, "slot": slot, "weight": anchor.weight,
                            "successes": anchor.successes, "failures": anchor.failures,
                            "latent_available": anchor.latent is not None,
                            "anchor_id": digest_json([task, seed, t, canonical, evaluation])[:20]})
    pair = centers(anchor_meta, max(solver._y))
    i = pair["I"]
    ctx = prefix_context(solver.observed_structures, solver._y, t, chemical(i["raw"])[1] if i else None)
    if i is None:
        ctx.update(near_count=None, comparable_count=None, near_fraction=None, low_contact=False)
    ctx["I_differs_from_stall_report"] = (i["evaluation"] != ctx["stall_incumbent_evaluation"]
                                          or i["canonical"] != ctx["stall_incumbent_identity"]) if i else None
    # Save the pre-fit and post-fit RNG. The native audit uses the exact post-fit
    # continuation stream. Other stages restore this model without calling fit again.
    before_fit = rng_state()
    model, _ = fit(ref, solver._features, solver._y)
    after_fit = rng_state()
    save_tensors(folder / "snapshot.pt", {
        "features": solver._features.detach().cpu(), "scores": solver._y,
        "latents": [a.latent.detach().cpu() for a in solver._anchors],
        "seen": sorted(solver._seen), "generated": sorted(solver._generated),
        "gp_state": model.state_dict(), "pre_fit_rng": before_fit, "post_fit_rng": after_fit,
    })
    configuration = solver.get_run_configuration()
    return {**ctx, **pair, **accounting, "status": "captured", "mode": args.capture_mode,
            "replay_kind": ("exact_prefix_with_platform_differences" if differences else "faithful_replay")
            if replay else None, "archive_platform_differences": differences,
            "prefix_raw": prefix_raw, "prefix_selfies": solver.observed_structures,
            "archived_initial_input_evidence": "ordered_selfies_and_hashed_guacamol_pool" if replay else None,
            "prefix_canonical": [chemical(raw)[0] for raw in prefix_raw],
            "configuration": configuration, "configuration_sha256": digest_json(configuration),
            "oracle_provenance": calls.provenance if calls else None,
            "snapshot_sha256": sha(folder / "snapshot.pt"), "next_bo_step": t - n + 1}


def restore(folder, report, ref):
    if sha(folder / "snapshot.pt") != report["snapshot_sha256"]:
        raise ValueError("Snapshot digest mismatch")
    state = load_tensors(folder / "snapshot.pt", rng=True)
    s = Recorder.__new__(Recorder)
    s.reference, s.black_box = ref, forbidden_oracle
    s._features = state["features"].to(ref.device)
    s._y, s._seen, s._generated = state["scores"], set(state["seen"]), set(state["generated"])
    s._anchors = [native.Anchor(a["raw"], a["score"], z.to(ref.device), a["weight"], a["successes"], a["failures"])
                  for a, z in zip(report["live_anchors"], state["latents"], strict=True)]
    s._initial_size = report["configuration"]["n_initial"]
    s._best = [max(s._y[:s._initial_size])] + np.maximum.accumulate(s._y)[s._initial_size:].tolist()
    s.observed_structures = list(report["prefix_selfies"])
    with native._double_precision_defaults():
        model = ref.fit_gp.__self__._build_model(s._features, s._features.new_tensor(s._y))
        model.load_state_dict(state["gp_state"])
        model.eval()
        acq = ref.acquisition(model, ref.device, max(s._y))
    return s, model, acq, state["post_fit_rng"]


def mix_starts(prior, anchors, weights):
    weights = prior.new_tensor(weights).reshape((-1,) + (1,) * (prior.ndim - 1))
    return weights * torch.stack(anchors) + (1 - weights.square()).sqrt() * prior


def endpoint(raw_selfies, raw, pair):
    decoded = raw_decode(raw_selfies)
    key, oracle_fp = chemical(raw)
    decoded_key, _ = chemical(decoded)
    substituted = raw == "Cc1ccccc1" and decoded_key is None
    status = ("substituted_invalid_decode" if substituted else "invalid_fingerprint" if oracle_fp is None
              else "readout_mismatch" if decoded_key != key else "valid")
    i_fp, c_fp = [chemical(pair[region]["raw"])[1] if pair[region] else None for region in ("I", "C")]
    return {"raw_selfies": raw_selfies, "raw_decoder_smiles": decoded, "oracle_input": raw,
            "canonical": key, "processor_substitution": substituted, "endpoint_status": status,
            "valid": status == "valid", **membership_from_fps(oracle_fp, i_fp, c_fp)}


def membership_from_fps(fp, i_fp, c_fp):
    from pilot_data import membership
    return membership(similarity(fp, i_fp), similarity(fp, c_fp), valid=fp is not None)


@torch.no_grad()
def decorate(s, model, acquisition, structures, features, raws, sources, report):
    scores = acquisition(features).reshape(-1).tolist()
    seen = {chemical(smiles)[0] for smiles in s._seen}
    duplicates, rows = set(), []
    for index, (structure, raw, source, score) in enumerate(zip(structures, raws, sources, scores, strict=True)):
        row = endpoint(structure, raw, report)
        key = row["canonical"]
        pred = s._prediction(model, features[index:index + 1], key, max(s._y))
        row.update(source, raw_seen=raw in s._seen, seen=key is not None and key in seen,
                   duplicate=key is not None and key in duplicates,
                   log_ei=score if math.isfinite(score) else None,
                   log_ei_status="finite" if math.isfinite(score) else str(score),
                   **{k: pred[k] for k in ("mean", "latent_std", "predictive_std",
                                           "analytic_expected_improvement", "missing_reason")})
        if pred["missing_reason"]:
            raise RuntimeError(f"Posterior diagnostics failed: {pred['missing_reason']}")
        duplicates.add(key)
        rows.append(row)
    return rows


def source_row(source, draw_id, position, weight, *, stream=None, replicate=None, source_region=None, slot=None):
    return {"draw_id": draw_id, "position_within_source": position, "stream_seed": stream,
            "replicate": replicate, "source_region": source_region, "weight": weight,
            "source_anchor_id": source["anchor_id"] if source else None,
            "source_identity": source["canonical"] if source else None,
            "source_slot": source["slot"] if source else None, "scheduled_slot": slot}


@torch.no_grad()
def native_audit(s, model, acquisition, report, post_fit_rng):
    last_scores = None

    def observe_acquisition(features):
        nonlocal last_scores
        last_scores = acquisition(features)
        return last_scores

    with preserve_rng_state():
        set_rng(post_fit_rng)
        s.tap = True
        try:
            selected, slots, latents, _, features, raws, _, ranked, stats = s._propose(observe_acquisition)
            raw_selfies = s.raw_selfies
        finally:
            s.tap = False
        sources = []
        for j, slot in enumerate(slots):
            active = slot < len(s._anchors)
            region = next((name for name in ("I", "C") if report[name] and report[name]["slot"] == slot), None)
            source = source_row(report["live_anchors"][slot] if active else None, j, j % 2 + 1,
                                s._anchors[slot].weight if active else 0, source_region=region, slot=slot)
            sources.append({**source, "experiment": "native_ten", "bridge_steps": native.BRIDGE_LEVELS - 1})
        rows = decorate(s, model, acquisition, raw_selfies, features, raws, sources, report)
    seen_pool, choices = set(), []
    for j, raw in enumerate(raws):
        if raw not in s._seen and raw not in seen_pool:
            choices.append(j)
        seen_pool.add(raw)
    eligible = choices or list(range(len(raws)))
    exact_scores = last_scores.reshape(-1).tolist()
    for index, exact in zip(eligible, exact_scores, strict=True):
        rows[index]["native_selection_log_ei"] = exact if math.isfinite(exact) else None
        rows[index]["native_selection_log_ei_status"] = "finite" if math.isfinite(exact) else str(exact)
    finite = [value for value in exact_scores if math.isfinite(value)]
    return {"rows": rows, "selected_draw_id": selected, "selected": rows[selected], "fallback": not choices,
            "rankable_raw_draw_ids": eligible, "ranked_canonical": ranked,
            "finite_log_ei_count": len(finite), "finite_log_ei_spread": max(finite) - min(finite) if finite else None,
            "finite_top_ties": finite.count(max(finite)) if finite else 0,
            "stats_per_bridge_level_aggregated_across_rows": stats, "oracle_calls": 0}, features, latents


@torch.no_grad()
def direct_decode(s, latents, report):
    tokens, _ = s.reference.flow.decode(latents, max_batch=native.DECODE_CHUNK)
    structures, _, raws = s._features_for_tokens(tokens)
    return [endpoint(structure, raw, report) for structure, raw in zip(structures, raws, strict=True)]


@torch.no_grad()
def controlled(s, model, acq, report, sources, *, stream, steps, decode_start):
    """Each batch uses explicit sources and the unchanged q=1 reference bridge."""
    ref = s.reference
    counters = {"guidance_acquisition_rows": 0, "guidance_acquisition_calls": 0}
    with preserve_rng_state():
        seed_python_numpy_and_torch(stream)
        if ref.device.type == "cuda":
            torch.cuda.synchronize(ref.device)
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record()
        wall = time.perf_counter()
        prior = ref.flow.sample_prior(len(sources))
        starts = mix_starts(prior, [s._anchors[a["source_slot"]].latent for a in sources],
                            [a["weight"] for a in sources])

        def log_tilt(tokens):
            _, features, _ = s._features_for_tokens(tokens)
            chunks = features.split(native.ACQ_CHUNK)
            counters["guidance_acquisition_rows"] += len(features)
            counters["guidance_acquisition_calls"] += len(chunks)
            return torch.cat([acq(chunk).reshape(-1) for chunk in chunks])

        latents, logits, stats = ref.rollout(
            ref.flow, starts, n_steps=steps, n_samples=native.SNIS_SAMPLES,
            a_min=native.RHO_MIN, a_max=native.RHO_MAX, log_tilt_fn=log_tilt,
            gamma_fn=lambda _: native.TEMPERATURE, update="mean", renorm=True,
            decode_max_batch=native.DECODE_CHUNK, q=s.batch_size)
        if ref.device.type == "cuda":
            end_event.record()
            end_event.synchronize()
            gpu_ms = start_event.elapsed_time(end_event)
        else:
            gpu_ms = None
        elapsed = time.perf_counter() - wall
        structures, features, raws = s._features_for_tokens(logits.argmax(dim=-1))
        rows = decorate(s, model, acq, structures, features, raws, sources, report)
        if decode_start:
            for row, initial in zip(rows, direct_decode(s, starts, report), strict=True):
                row["decoded_start"] = initial
    return rows, features.detach().cpu(), latents.detach().cpu(), {
        **counters, "inner_decoded_rows": counters["guidance_acquisition_rows"],
        "final_decoded_rows": len(sources), "additional_start_decoded_rows": len(sources) if decode_start else 0,
        "rollout_elapsed_seconds": elapsed, "rollout_cuda_event_ms": gpu_ms,
        "stats_per_bridge_level_aggregated_across_rows": stats}


def draw_batches(s, model, acq, report, task, seed, diagnostic_seed, *, weights, per_source,
                 experiment, steps=native.BRIDGE_LEVELS - 1, decode_start=False):
    from afgg.seqflow_rollout import a_schedule
    rows, xs, zs, work = [], [], [], []
    for region in ("I", "C"):
        source = report[region]
        if source is None:
            continue
        for weight in weights:
            for offset in range(0, per_source, native.POOL_SIZE):
                count = min(native.POOL_SIZE, per_source - offset)
                replicate = offset // native.POOL_SIZE
                stream = stable_seed(diagnostic_seed, task, seed, report["checkpoint_evaluation"],
                                     experiment, source["anchor_id"], replicate)
                batch = [source_row(source, len(rows) + j, offset + j + 1, weight, stream=stream,
                                    replicate=replicate, source_region=region) for j in range(count)]
                for row in batch:
                    row.update(experiment=experiment, bridge_steps=steps)
                out, features, latents, compute = controlled(
                    s, model, acq, report, batch, stream=stream, steps=steps, decode_start=decode_start)
                rows.extend(out)
                xs.append(features)
                zs.append(latents)
                work.append({"source_region": region, "weight": weight, "stream_seed": stream,
                             "replicate": replicate, **compute})
    grid = a_schedule(steps, native.RHO_MIN, native.RHO_MAX)
    keys_by_cell = {}
    for row in rows:
        cell = None if experiment == "master_bank" else (row["source_region"], row["weight"])
        seen = keys_by_cell.setdefault(cell, set())
        key = row["canonical"]
        row["duplicate"] = key is not None and key in seen
        seen.add(key)
    return rows, (torch.cat(xs) if xs else None), (torch.cat(zs) if zs else None), {
        "grid": grid, "snis_samples_per_level": native.SNIS_SAMPLES, "batches": work,
        "raw_endpoints": len(rows), "oracle_calls": 0,
        "rng_coupling": "one independent prior row per draw; same batch stream across weights/depths"}

