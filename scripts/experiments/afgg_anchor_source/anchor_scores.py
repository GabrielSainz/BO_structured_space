"""Private scores and durable oracle reservations. The policy receives one reveal."""

import errno
import os
import time
from contextlib import contextmanager
from math import isfinite
from pathlib import Path

from pilot_data import chemical, digest_json, io_path, read_json, sha, write_json

from anchor_archive import require


def archive_labels(case):
    path = case["folder"] / "private_labels.json"
    document = read_json(path)
    provenance = document["provenance"]
    task = case["task"]
    require((provenance["task"], provenance["representation"], provenance["direction"])
            == (task, "SMILES", "maximize"), "Archived oracle provenance disagrees with task or score direction")
    runtime = case["capture"]["configuration"]["versions"]
    require(all(provenance["versions"][k] == runtime[k] for k in ("PyTDC", "poli-core", "rdkit"))
            and provenance["versions"].get("scikit-learn") and provenance.get("tdc_oracle_sha256")
            and (task != "drd2_docking" or provenance.get("classifier_sha256")), "Incomplete or inconsistent oracle version")
    allowed = {row["canonical"]: row["oracle_input"] for row in case["rows"]}
    scores = {}
    for row in document["attempts"]:
        key = row["canonical"]
        if row["status"] == "scored" and key in allowed:
            require(chemical(row["oracle_input"])[0] == key and isfinite(row["score"]), "Invalid archived label row")
            require(scores.get(key, row["score"]) == row["score"], "Conflicting repeated archived label")
            scores[key] = row["score"]
    require(scores.keys() == allowed.keys(), "Original bank has missing verified labels")
    if case["capture"].get("oracle_provenance") is not None:
        require(case["capture"]["oracle_provenance"] == provenance, "Capture and endpoint oracle provenance differ")
    return provenance, scores, sha(path)


def score_key(provenance, canonical):
    return digest_json([provenance, canonical])


@contextmanager
def cache_lock(folder):
    """Use the shared filesystem's locking, including across Slurm workers."""
    folder = io_path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".cache.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    time.sleep(.1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


class ScoreCache:
    def __init__(self, path, archived_scores, provenance, score_one):
        self.path = Path(path)
        self.archived_scores = archived_scores
        self.provenance = provenance
        self.score_one = score_one

    def reveal(self, selection, receipt, case_index):
        canonical = selection["canonical"]
        key = score_key(self.provenance, canonical)
        with cache_lock(self.path.parent):
            ledger = read_json(self.path) if io_path(self.path).is_file() else {}
            previous = ledger.get(key)
            if previous is not None:
                if previous["status"] == "scored":
                    if key in self.archived_scores:
                        require(self.archived_scores[key] == previous["score"], "Archived and fresh score receipts disagree")
                    status = "fresh" if previous["receipt"] == receipt else "shared_cache"
                    return previous["score"], status
                if previous["status"] == "reserved":
                    # The prior owner has released the lock or exited. Its call
                    # may have reached PMO, so this release must charge it once.
                    previous.update(status="ambiguous", error="Process ended without a durable oracle receipt")
                    write_json(self.path, ledger)
                raise RuntimeError(f"Unresolved {previous['status']} oracle attempt for {canonical} ({key})")
            if key in self.archived_scores:
                return self.archived_scores[key], "archive_cache"
            require(chemical(selection["oracle_input"])[0] == canonical, "Committed oracle input changed identity")
            entry = {"canonical": canonical, "oracle_input": selection["oracle_input"], "receipt": receipt,
                     "case_index": case_index, "provenance": self.provenance, "status": "reserved",
                     "started_unix": time.time()}
            ledger[key] = entry
            write_json(self.path, ledger)
            try:
                score = self.score_one(selection["oracle_input"])
                require(isfinite(score), "Oracle response was nonfinite")
            except Exception as exc:
                entry.update(status="failed", error=f"{type(exc).__name__}: {exc}", ended_unix=time.time())
                write_json(self.path, ledger)
                raise
            entry.update(score=score, status="scored", ended_unix=time.time())
            write_json(self.path, ledger)
            return score, "fresh"
