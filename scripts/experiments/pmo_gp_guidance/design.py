"""Freeze the GuacaMol bank and dense panels before opening an oracle."""

import importlib.metadata
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import selfies
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from hdbo_benchmark.evaluation.metric_io import digest_json, io_path, read_json, write_json
from hdbo_benchmark.evaluation.molecular_metrics import FINGERPRINT
from hdbo_benchmark.solvers import afgg_seqflow as native
from pilot_data import atomic_file, csv_rows, sha


TASKS = {
    "albuterol_similarity": "Albuterol similarity",
    "drd2_docking": "DRD2 classifier",
    "osimetrinib_mpo": "Osimertinib MPO",
    "ranolazine_mpo": "Ranolazine MPO",
    "scaffold_hop": "Scaffold hop",
}
SEED = 42
ORDER_SEEDS = (1, 2, 3)
COUNT_FP = {"type": "Morgan_count", "radius": 3, "folded_size": 2048,
            "use_chirality": False, "dtype": "float64", "rdkit_version": rdBase.rdkitVersion}
SOURCE = "data/guacamol_train_data_first_20k.csv"
VOCAB = "data/guacamol_vocab.json"
DESIGN = {"seed": SEED, "bank_size": 1000, "test_size": 200, "training_sizes": [80, 300, 800],
          "order_seeds": list(ORDER_SEEDS), "full_order_seed": 1, "full_fit_seed": 1,
          "max_centers_sampled": 256, "max_panels": 3, "panel_size": 40, "panel_train_size": 20,
          "neighbor_similarity_min": .50, "between_center_similarity_max": .35}


def offline_reference(root):
    root = Path(root).resolve()
    files = (SOURCE, VOCAB, "afgg/process_input.py", "afgg/bo_module.py")
    hashes = {}
    for name in files:
        if not io_path(root / name).is_file():
            raise FileNotFoundError(f"Missing AFGG release input: {root / name}")
        hashes[name] = sha(root / name)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import afgg
    from afgg.bo_module import build_gp_trainer
    from afgg.process_input import ProcessInputMolecule

    if Path(afgg.__file__).resolve().parent != root / "afgg":
        raise ValueError(f"Imported afgg does not match {root}")
    device = torch.device("cpu")
    process = ProcessInputMolecule(root / VOCAB, device=device, n_workers=1)
    fit_gp = build_gp_trainer("tanimoto", device, noise_min=1e-4).fit
    provenance = {
        "reference_sha256": hashes,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("numpy", "torch", "botorch", "gpytorch", "gauche", "rdkit", "selfies", "scipy")},
        "python": sys.version.split()[0],
        "threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "count_fingerprint": COUNT_FP, "locality_fingerprint": FINGERPRINT, "design": DESIGN,
        "runner_sha256": {name: sha(Path(__file__).with_name(name))
                          for name in ("design.py", "offline.py")},
    }
    return SimpleNamespace(process=process, fit_gp=fit_gp, device=device, provenance=provenance)


def molecule(smiles):
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles) if smiles else None
    return mol if mol is not None and mol.GetNumAtoms() else None


def canonical(mol):
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None


def bit_fingerprints(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    return [generator.GetFingerprint(molecule(key)) for key in smiles]


def eligible_pool(source, process):
    # Read only structures. The release also includes oracle-score columns.
    frame = pd.read_csv(io_path(source), usecols=["smile", "selfie"], dtype=str, keep_default_na=False)
    pool, exclusions, seen = [], [], set()
    for offset in range(0, len(frame), 256):
        batch = []
        for i, row in enumerate(frame.iloc[offset:offset + 256].itertuples(index=False), offset + 1):
            entry = {"source_row": i, "input_smiles": row.smile, "input_selfies": row.selfie}
            key = canonical(molecule(row.smile))
            entry["canonical"] = key
            if key is None:
                exclusions.append(dict(entry, reason="invalid_source_smiles"))
                continue
            try:
                decoded = selfies.decoder(row.selfie)
            except selfies.DecoderError:
                exclusions.append(dict(entry, reason="selfies_decode_error"))
                continue
            batch.append((entry, decoded))
        if not batch:
            continue
        features, readouts = process.selfies_list_to_fingerprint_tensors(
            [entry["input_selfies"] for entry, _ in batch])
        for (entry, decoded), raw, feature_ok in zip(
                batch, readouts, (features.isfinite().all(1) & (features.sum(1) > 0)).tolist(), strict=True):
            key = entry["canonical"]
            entry["processor_smiles"] = raw
            decoded_key = canonical(molecule(decoded))
            if raw != decoded and raw == "Cc1ccccc1" and decoded_key is None:
                reason = "processor_substitution"
            elif decoded_key is None:
                reason = "invalid_decoded_smiles"
            elif decoded_key != key or canonical(molecule(raw)) != key:
                reason = "canonical_identity_changed"
            elif not feature_ok:
                reason = "invalid_fingerprint"
            elif key in seen:
                reason = "duplicate_canonical_identity"
            else:
                seen.add(key)
                pool.append(entry)
                continue
            exclusions.append(dict(entry, reason=reason))
    return pool, exclusions


def choose_panels(keys, rng, *, max_centers=256, max_panels=3, panel_size=40, train_size=20):
    fingerprints = bit_fingerprints(keys)
    candidates = rng.choice(len(keys), min(max_centers, len(keys)), replace=False).tolist()
    neighborhoods = {}
    for i in candidates:
        scores = DataStructs.BulkTanimotoSimilarity(fingerprints[i], fingerprints)
        neighbors = [(j, score) for j, score in enumerate(scores) if j != i and score >= .50]
        neighborhoods[i] = sorted(neighbors, key=lambda pair: (-pair[1], keys[pair[0]]))
    used, centers, panels, rounds = set(), [], [], []
    for _ in range(max_panels):
        available = {
            i: [(j, score) for j, score in neighborhoods[i] if j not in used]
            for i in candidates if i not in used and all(
                DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[c]) <= .35 for c in centers)
        }
        rounds.append({"eligible_centers": len(available),
                       "centers_with_enough_neighbors": sum(len(n) >= panel_size - 1 for n in available.values()),
                       "max_available_neighbors": max((len(n) for n in available.values()), default=None)})
        if not available:
            break
        center = min(available, key=lambda i: (-len(available[i]), keys[i]))
        if len(available[center]) < panel_size - 1:
            break
        neighbors = available[center][:panel_size - 1]
        train = set(rng.choice([j for j, _ in neighbors], train_size - 1, replace=False).tolist())
        centers.append(center)
        used.update([center, *(j for j, _ in neighbors)])
        panels.append({"name": f"panel_{len(panels) + 1}", "center": keys[center],
                       "available_neighbors_at_selection": len(available[center]),
                       "members": [{"canonical": keys[center], "split": "train", "center_similarity": 1.0},
                                   *[{"canonical": keys[j], "split": "train" if j in train else "test",
                                      "center_similarity": score} for j, score in neighbors]]})
    return panels, [keys[i] for i in candidates], rounds


def check_design(bank):
    test = set(bank["test"])
    orders = bank["training_orders"]
    train = set(orders["1"])
    if (len(bank["test"]) != 200 or len(test) != 200 or len(train) != 800 or train & test
            or set(orders) != {"1", "2", "3"} or
            any(len(order) != 800 or set(order) != train for order in orders.values())):
        raise ValueError("Invalid locked test set or nested training orders")
    all_ids = train | test
    for panel in bank["panels"]:
        members = panel["members"]
        keys = {row["canonical"] for row in members}
        if (len(members) != 40 or len(keys) != 40 or all_ids & keys
                or sum(row["split"] == "train" for row in members) != 20
                or sum(row["split"] == "test" for row in members) != 20
                or members[0]["canonical"] != panel["center"] or members[0]["split"] != "train"):
            raise ValueError(f"Invalid panel or partition: {panel['name']}")
        all_ids.update(keys)
    if len(bank["panels"]) > 3 or all_ids != {row["canonical"] for row in bank["molecules"]}:
        raise ValueError("Manifest membership is inconsistent")


def prepare(root, run, ref):
    target = run / "bank.json"
    if io_path(target).exists():
        bank = read_json(target)
        content = {key: value for key, value in bank.items() if key != "design_sha256"}
        provenance = lambda payload: {k: v for k, v in payload.items() if k != "runner_sha256"}
        if (provenance(bank["provenance"]) != provenance(ref.provenance)
                or digest_json(content) != bank["design_sha256"]
                or sha(run / "features.npy") != bank["features_sha256"]
                or sha(run / "exclusions.csv") != bank["exclusions_sha256"]):
            raise ValueError("Run directory already contains a different design, reference, or feature matrix")
        check_design(bank)
        return bank
    pool, exclusions = eligible_pool(root / SOURCE, ref.process)
    if len(pool) < 1000:
        raise ValueError(f"Source has only {len(pool)} eligible canonical identities")
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(pool), 1000, replace=False)
    global_rows = [pool[i] for i in chosen]
    global_ids = [row["canonical"] for row in global_rows]
    test, train = global_ids[:200], global_ids[200:]
    orders = {str(seed): np.random.default_rng(seed).permutation(train).tolist() for seed in ORDER_SEEDS}
    global_set = set(global_ids)
    remaining = {row["canonical"]: row for row in pool if row["canonical"] not in global_set}
    panels, centers, rounds = choose_panels(list(remaining), rng)
    molecules = [dict(row, partition="global_test" if i < 200 else "global_train")
                 for i, row in enumerate(global_rows)]
    molecules += [dict(remaining[member["canonical"]], partition=f"{panel['name']}_{member['split']}")
                  for panel in panels for member in panel["members"]]
    features, readouts = ref.process.selfies_list_to_fingerprint_tensors([row["input_selfies"] for row in molecules])
    if readouts != [row["processor_smiles"] for row in molecules]:
        raise ValueError("Native processor changed readouts on the selected molecules")
    bank = {"schema": 1, "source_file": SOURCE, "source_row_numbering": "1-based data rows, excluding header",
            "source_rows": len(pool) + len(exclusions), "eligible_canonical_count": len(pool),
            "exclusion_count": len(exclusions), "provenance": ref.provenance,
            "molecules": molecules, "test": test, "training_orders": orders,
            "candidate_centers": centers, "panel_selection_rounds": rounds, "panels": panels}
    check_design(bank)
    with atomic_file(run / "features.npy", "wb") as stream:
        np.save(stream, features.numpy(), allow_pickle=False)
    csv_rows(run / "membership.csv", molecules)
    csv_rows(run / "exclusions.csv", exclusions,
             ("source_row", "input_smiles", "input_selfies", "canonical", "processor_smiles", "reason"))
    bank["features_sha256"] = sha(run / "features.npy")
    bank["exclusions_sha256"] = sha(run / "exclusions.csv")
    bank["design_sha256"] = digest_json(bank)
    write_json(target, bank)
    return bank
