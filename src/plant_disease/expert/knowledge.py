"""Load and index the expert knowledge base."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_DATA_DIR = Path(__file__).with_name("data")


class KnowledgeError(RuntimeError):
    """Raised when the bundled knowledge base is missing or malformed."""


@lru_cache(maxsize=1)
def load_kb() -> dict[str, dict]:
    """Return the knowledge base keyed by the 38 classifier class names."""
    path = _DATA_DIR / "diseases.json"
    if not path.exists():
        raise KnowledgeError(f"knowledge base not found: {path}")
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise KnowledgeError("diseases.json must contain a list of entries")
    return {entry["class_name"]: entry for entry in entries}


@lru_cache(maxsize=1)
def load_symptom_vocabulary() -> dict[str, dict]:
    """Return the controlled symptom vocabulary keyed by symptom id."""
    path = _DATA_DIR / "symptoms.json"
    if not path.exists():
        raise KnowledgeError(f"symptom vocabulary not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def class_names() -> list[str]:
    return sorted(load_kb())


def hosts() -> list[str]:
    """Display names of the host plants, sorted."""
    return sorted({entry["host"] for entry in load_kb().values()})


def classes_for_host(host: str) -> list[dict]:
    host_lower = host.strip().lower()
    return [entry for entry in load_kb().values() if entry["host"].lower() == host_lower]


def symptoms_for_host(host: str) -> list[str]:
    """Symptom ids that occur in at least one class of this host."""
    ids: set[str] = set()
    for entry in classes_for_host(host):
        ids.update(symptom["id"] for symptom in entry.get("symptoms", []))
    return sorted(ids)


def entry(class_name: str) -> dict:
    try:
        return load_kb()[class_name]
    except KeyError as exc:
        raise KnowledgeError(f"unknown class: {class_name}") from exc
