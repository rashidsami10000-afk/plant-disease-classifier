"""Validate and normalise user-supplied case data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import knowledge
from .schema import Case

HUMIDITY_LEVELS = ("low", "moderate", "high")


@dataclass
class NormalisedCase:
    crop: str | None
    image_probs: dict[str, float] | None
    symptoms: set[str] = field(default_factory=set)
    environment: dict[str, Any] = field(default_factory=dict)


def _canonical_host(crop: str) -> str:
    matches = [host for host in knowledge.hosts() if host.lower() == crop.strip().lower()]
    if not matches:
        raise ValueError(
            f"unknown crop {crop!r}; expected one of: {', '.join(knowledge.hosts())}"
        )
    return matches[0]


def normalise(case: Case) -> NormalisedCase:
    """Validate a :class:`Case` and return canonical values.

    Raises ``ValueError`` with a readable message for bad crops, symptom ids or
    environment values, so the CLI and app can show the problem directly.
    """
    kb = knowledge.load_kb()
    vocabulary = knowledge.load_symptom_vocabulary()

    crop = _canonical_host(case.crop) if case.crop else None

    image_probs = None
    if case.image_probs is not None:
        if not case.image_probs:
            raise ValueError("image_probs is empty")
        unknown = sorted(set(case.image_probs) - set(kb))
        if unknown:
            raise ValueError(f"unknown classes in image_probs: {', '.join(unknown)}")
        probs = {name: float(value) for name, value in case.image_probs.items()}
        if any(value < 0 for value in probs.values()):
            raise ValueError("image_probs must be non-negative")
        total = sum(probs.values())
        if total <= 0:
            raise ValueError("image_probs must contain at least one positive value")
        # Accept unnormalised scores as well as true probabilities.
        image_probs = {name: value / total for name, value in probs.items()}

    symptoms = {str(symptom) for symptom in case.symptoms}
    unknown_symptoms = sorted(symptoms - set(vocabulary))
    if unknown_symptoms:
        raise ValueError(f"unknown symptom ids: {', '.join(unknown_symptoms)}")

    environment: dict[str, Any] = {}
    if "humidity" in case.environment and case.environment["humidity"] is not None:
        humidity = str(case.environment["humidity"]).strip().lower()
        if humidity not in HUMIDITY_LEVELS:
            raise ValueError(
                f"humidity must be one of {', '.join(HUMIDITY_LEVELS)}; got {humidity!r}"
            )
        environment["humidity"] = humidity
    if "temperature_c" in case.environment and case.environment["temperature_c"] is not None:
        try:
            environment["temperature_c"] = float(case.environment["temperature_c"])
        except (TypeError, ValueError) as exc:
            raise ValueError("temperature_c must be a number") from exc

    return NormalisedCase(
        crop=crop, image_probs=image_probs, symptoms=symptoms, environment=environment
    )
