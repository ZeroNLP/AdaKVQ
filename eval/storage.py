"""Immutable run inputs and atomic per-sample results."""

import fcntl
import gzip
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def serialize(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(
        value.encode() if isinstance(value, str) else serialize(value)
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = serialize(value) + b"\n"
    tmp.write_bytes(gzip.compress(data, compresslevel=3, mtime=0) if path.suffix == ".gz" else data)
    tmp.replace(path)


def bind_json(path, value):
    if not path.exists():
        atomic_json(path, value)
    elif read_json(path) != value:
        raise ValueError(f"Frozen data changed at {path}. Use a new output directory.")


@contextmanager
def lock(run, name="run"):
    run.mkdir(parents=True, exist_ok=True)
    with (run / f".{name}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_run(run):
    manifest = read_json(run / "manifest.json")
    questions = read_json(run / "questions.json")
    if digest(questions) != manifest["questions_sha256"]:
        raise ValueError(f"Question set changed for {run}")
    repeats = manifest["repeats"]
    samples = []
    for q in questions:
        for rep in range(repeats):
            i = len(samples)
            samples.append(dict(q, index=i, repeat_id=rep, sample_id=f"{i:06d}"))
    return manifest, samples
