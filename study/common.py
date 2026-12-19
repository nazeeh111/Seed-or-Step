"""Shared constants. Random streams are separated by purpose, question and arm."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "study/protocol.json").read_text())
WORK = ROOT / "work"
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def seed(*labels):
    raw = json.dumps(labels, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def category(difference, margin):
    return int(difference > margin) - int(difference < -margin) + 1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, data: bytes):
    """Publish a complete file only. A stale .part file is never read as data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as out:
        out.write(data)
        out.flush()
    tmp.replace(path)
