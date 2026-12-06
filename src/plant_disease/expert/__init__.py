"""Hybrid expert-system layer for the plant-disease classifier.

The classifier is the perception layer: it turns a leaf photo into class
probabilities. This package adds a curated knowledge base, transparent evidence
scoring, a confidence gate, a differential diagnosis and management advice.

Two entry points are supported through the same :func:`diagnose` call:

- image first: pass ``image_probs`` from :func:`plant_disease.predict_image`
- symptom first: pass ``crop`` and ``symptoms`` (and optionally ``environment``)

Example
-------
>>> from plant_disease.expert import Case, diagnose
>>> result = diagnose(Case(crop="Tomato", symptoms={"concentric_rings", "yellow_halo"}))
>>> result.status.value
'differential'
"""

from __future__ import annotations

import json
from pathlib import Path

from .engine import diagnose as _diagnose
from .explain import render_text
from .facts import HUMIDITY_LEVELS, normalise
from .knowledge import (
    KnowledgeError,
    class_names,
    classes_for_host,
    hosts,
    load_kb,
    load_symptom_vocabulary,
    symptoms_for_host,
)
from .recommend import DISCLAIMER
from .schema import Candidate, Case, Diagnosis, Lookalike, Recommendation, Status

__all__ = [
    "Candidate",
    "Case",
    "Diagnosis",
    "HUMIDITY_LEVELS",
    "KnowledgeError",
    "Lookalike",
    "Recommendation",
    "Status",
    "class_names",
    "classes_for_host",
    "diagnose",
    "hosts",
    "load_calibration",
    "load_kb",
    "load_symptom_vocabulary",
    "normalise",
    "render_text",
    "symptoms_for_host",
    "DISCLAIMER",
]


def _calibration_path() -> Path:
    # src/plant_disease/expert/__init__.py -> repo root / artifacts
    from ..config import ARTIFACTS_DIR

    return ARTIFACTS_DIR / "calibration.json"


def load_calibration() -> dict:
    """Return the temperature-calibration record, or an empty dict if absent."""
    path = _calibration_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def diagnose(case: Case, temperature: float | None = None) -> Diagnosis:
    """Diagnose ``case`` using the bundled knowledge base.

    Parameters
    ----------
    case:
        The evidence supplied by the caller. At least one of ``image_probs`` or
        ``symptoms`` must be present.
    temperature:
        Optional softmax temperature. When omitted, the value recorded in
        ``artifacts/calibration.json`` is used if it exists, otherwise ``1.0``.
    """
    if temperature is None:
        temperature = float(load_calibration().get("temperature", 1.0) or 1.0)
    return _diagnose(case, temperature=temperature)
