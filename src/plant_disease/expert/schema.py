"""Data structures for the expert-system layer.

The classifier answers "which of the 38 classes is in this photo". These structures
carry that answer through a rule layer that can explain it, compare alternatives and
attach management advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Status(str, Enum):
    """How much the evidence supports a single diagnosis."""

    CONFIDENT = "confident"
    DIFFERENTIAL = "differential"
    INCONCLUSIVE = "inconclusive"


@dataclass
class Case:
    """Everything the user can tell the engine.

    Every field is optional. With neither an image nor symptoms the engine returns
    ``inconclusive`` instead of guessing.
    """

    crop: str | None = None
    image_probs: dict[str, float] | None = None
    symptoms: set[str] = field(default_factory=set)
    environment: dict[str, Any] = field(default_factory=dict)


@dataclass
class Evidence:
    """One line of the reasoning trace."""

    source: str
    detail: str
    candidate: str | None = None


@dataclass
class Candidate:
    """A class that survived the crop filter, with its component scores."""

    class_name: str
    host: str
    condition: str
    score: float
    image_score: float
    symptom_score: float
    environment_score: float
    matched_symptoms: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "host": self.host,
            "condition": self.condition,
            "score": round(self.score, 4),
            "image_score": round(self.image_score, 4),
            "symptom_score": round(self.symptom_score, 4),
            "environment_score": round(self.environment_score, 4),
            "matched_symptoms": list(self.matched_symptoms),
        }


@dataclass
class Lookalike:
    """An alternative diagnosis and what separates it from the primary."""

    class_name: str
    condition: str
    distinguishing: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "condition": self.condition,
            "distinguishing": self.distinguishing,
        }


@dataclass
class Recommendation:
    """Structured, non-prescriptive management advice."""

    cultural: list[str] = field(default_factory=list)
    biological: list[str] = field(default_factory=list)
    chemical: list[dict[str, str]] = field(default_factory=list)
    prevention: list[str] = field(default_factory=list)
    monitoring: list[str] = field(default_factory=list)
    disclaimer: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "cultural": list(self.cultural),
            "biological": list(self.biological),
            "chemical": list(self.chemical),
            "prevention": list(self.prevention),
            "monitoring": list(self.monitoring),
            "disclaimer": self.disclaimer,
        }


@dataclass
class Diagnosis:
    """The full result returned by :func:`plant_disease.expert.diagnose`."""

    status: Status
    primary: Candidate | None
    candidates: list[Candidate]
    differential: list[Lookalike]
    explanation: list[str]
    evidence: list[Evidence]
    recommendations: Recommendation
    warnings: list[str]
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "primary": self.primary.as_dict() if self.primary else None,
            "candidates": [c.as_dict() for c in self.candidates],
            "differential": [d.as_dict() for d in self.differential],
            "explanation": list(self.explanation),
            "evidence": [
                {"source": e.source, "detail": e.detail, "candidate": e.candidate}
                for e in self.evidence
            ],
            "recommendations": self.recommendations.as_dict(),
            "warnings": list(self.warnings),
            "confidence": round(self.confidence, 4),
        }
