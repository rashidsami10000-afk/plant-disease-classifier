"""Forward-chaining diagnosis over image, symptom and environment evidence.

The engine is deliberately small and auditable: candidates are filtered by crop,
each evidence source produces a 0-1 score, the scores are combined with explicit
weights, and a gate decides whether the result is confident, a differential or
inconclusive. Every step is written into the explanation so the app can show it.
"""

from __future__ import annotations

import math

from . import differential as differential_mod
from . import knowledge
from . import recommend as recommend_mod
from .facts import normalise
from .schema import Candidate, Case, Diagnosis, Evidence, Status

# Relative trust in each source. Environment never dominates.
BASE_WEIGHTS_COMBINED = {"image": 0.6, "symptom": 0.3, "environment": 0.1}
BASE_WEIGHTS_SYMPTOM = {"symptom": 0.8, "environment": 0.2}
BASE_WEIGHTS_IMAGE = {"image": 0.9, "environment": 0.1}

IMAGE_CONFIDENCE = 0.55
IMAGE_MARGIN = 0.15
IMAGE_ENTROPY = 1.5
SYMPTOM_COVERAGE = 0.50
SYMPTOM_ONLY_COVERAGE = 0.60
SCORE_MARGIN = 0.05
SYMPTOM_SCORE_MARGIN = 0.10
DIFFERENTIAL_WINDOW = 0.12
CONFLICT_PROBABILITY = 0.60


def _label(entry: dict) -> str:
    return f"{entry['host']} / {entry['condition']}"


def _temperature_scale(probs: dict[str, float], temperature: float) -> dict[str, float]:
    """Apply temperature scaling to probabilities: p' proportional to p**(1/T)."""
    if temperature <= 0:
        temperature = 1.0
    adjusted = {
        name: (value ** (1.0 / temperature)) if value > 0 else 0.0
        for name, value in probs.items()
    }
    total = sum(adjusted.values())
    if total <= 0:
        return {name: 0.0 for name in probs}
    return {name: value / total for name, value in adjusted.items()}


def _symptom_score(entry: dict, observed: set[str]) -> tuple[float, list[str], float]:
    weights = {item["id"]: float(item["weight"]) for item in entry.get("symptoms", [])}
    matched = [sid for sid in weights if sid in observed]
    total = sum(weights.values())
    score = sum(weights[sid] for sid in matched) / total if total else 0.0
    strongest = max((weights[sid] for sid in matched), default=0.0)
    return score, matched, strongest


def _environment_score(entry: dict, environment: dict) -> float:
    favourable = entry.get("favorable", {})
    parts: list[float] = []

    if "humidity" in environment and "humidity" in favourable:
        order = {"low": 0, "moderate": 1, "high": 2}
        wanted = favourable["humidity"]
        observed = environment["humidity"]
        if isinstance(wanted, list):
            parts.append(1.0 if observed in wanted else 0.0)
        else:
            distance = abs(order[observed] - order.get(wanted, 1))
            parts.append(max(0.0, 1.0 - distance / 2))

    if "temperature_c" in environment and "temperature_c" in favourable:
        low, high = favourable["temperature_c"]
        value = environment["temperature_c"]
        if low <= value <= high:
            parts.append(1.0)
        else:
            distance = min(abs(value - low), abs(value - high))
            parts.append(max(0.0, 1.0 - distance / 10.0))

    return sum(parts) / len(parts) if parts else 0.0


def _symptom_label(symptom_id: str) -> str:
    vocabulary = knowledge.load_symptom_vocabulary()
    return vocabulary.get(symptom_id, {}).get("label", symptom_id.replace("_", " "))


def diagnose(case: Case, temperature: float = 1.0, kb: dict[str, dict] | None = None) -> Diagnosis:
    """Diagnose a case using the bundled knowledge base."""
    kb = kb or knowledge.load_kb()
    case = normalise(case)
    warnings: list[str] = []
    entries = list(kb.values())

    # 1. Crop filter, unless the image strongly contradicts the declared crop.
    if case.crop:
        conflict = False
        if case.image_probs:
            top_name = max(case.image_probs, key=case.image_probs.get)
            if (
                kb[top_name]["host"].lower() != case.crop.lower()
                and case.image_probs[top_name] >= CONFLICT_PROBABILITY
            ):
                conflict = True
                warnings.append(
                    f"Conflicting evidence: the image looks most like {_label(kb[top_name])} "
                    f"({case.image_probs[top_name]:.0%}) but the selected crop is {case.crop}. "
                    "Both were kept as candidates."
                )
        if not conflict:
            entries = [e for e in entries if e["host"].lower() == case.crop.lower()]

    if not entries:
        entries = list(kb.values())
        warnings.append("No classes matched the selected crop; all classes were considered.")

    has_image = bool(case.image_probs)
    has_symptoms = bool(case.symptoms)

    if not has_image and not has_symptoms:
        return _empty_result(
            "No image and no symptoms were supplied, so there is nothing to reason from.",
            warnings,
        )

    # 2. Image evidence, conditioned on the surviving candidates.
    q: dict[str, float] = {}
    q1 = q2 = margin = entropy = 0.0
    if has_image:
        raw = {e["class_name"]: case.image_probs.get(e["class_name"], 0.0) for e in entries}
        total = sum(raw.values())
        if total <= 0:
            warnings.append(
                "The image probabilities fell outside the selected crop; image evidence was ignored."
            )
            has_image = False
        else:
            raw = {name: value / total for name, value in raw.items()}
            q = _temperature_scale(raw, temperature)
            ordered = sorted(q.values(), reverse=True)
            q1 = ordered[0]
            q2 = ordered[1] if len(ordered) > 1 else 0.0
            margin = q1 - q2
            entropy = -sum(p * math.log(p) for p in q.values() if p > 0)

    # 3. Weights, renormalised over the sources that are actually present.
    if has_image and has_symptoms:
        base = dict(BASE_WEIGHTS_COMBINED)
    elif has_symptoms:
        base = dict(BASE_WEIGHTS_SYMPTOM)
    else:
        base = dict(BASE_WEIGHTS_IMAGE)

    active = [
        source
        for source in base
        if (source == "image" and has_image)
        or (source == "symptom" and has_symptoms)
        or (source == "environment" and case.environment)
    ]
    denominator = sum(base[source] for source in active) or 1.0
    weights = {source: base[source] / denominator for source in active}

    # 4. Score every candidate.
    candidates: list[Candidate] = []
    for entry in entries:
        if has_symptoms:
            symptom_score, matched, _ = _symptom_score(entry, case.symptoms)
        else:
            symptom_score, matched = 0.0, []
        environment_score = (
            _environment_score(entry, case.environment) if case.environment else 0.0
        )
        image_score = q.get(entry["class_name"], 0.0) if has_image else 0.0
        score = (
            weights.get("image", 0.0) * image_score
            + weights.get("symptom", 0.0) * symptom_score
            + weights.get("environment", 0.0) * environment_score
        )
        candidates.append(
            Candidate(
                class_name=entry["class_name"],
                host=entry["host"],
                condition=entry["condition"],
                score=score,
                image_score=image_score,
                symptom_score=symptom_score,
                environment_score=environment_score,
                matched_symptoms=matched,
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.class_name))
    top = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    score_margin = top.score - (second.score if second else 0.0)
    top_entry = kb[top.class_name]

    # 5. Decision gate.
    image_ok = (
        has_image
        and q1 >= IMAGE_CONFIDENCE
        and margin >= IMAGE_MARGIN
        and entropy <= IMAGE_ENTROPY
    )
    symptom_ok = (not has_symptoms) or top.symptom_score >= SYMPTOM_COVERAGE
    _, _, strongest_symptom = _symptom_score(top_entry, case.symptoms) if has_symptoms else (0.0, [], 0.0)

    confident_image = has_image and image_ok and symptom_ok and score_margin >= SCORE_MARGIN
    confident_symptom = (
        not has_image
        and has_symptoms
        and top.symptom_score >= SYMPTOM_ONLY_COVERAGE
        and score_margin >= SYMPTOM_SCORE_MARGIN
        and (len(case.symptoms) >= 2 or strongest_symptom >= 0.8)
    )

    if confident_image or confident_symptom:
        status = Status.CONFIDENT
    elif top.score > 0:
        status = Status.DIFFERENTIAL
    else:
        status = Status.INCONCLUSIVE

    differential = (
        differential_mod.build(top_entry, candidates[1:], kb, window=DIFFERENTIAL_WINDOW)
        if status is Status.DIFFERENTIAL
        else []
    )

    if status is Status.INCONCLUSIVE and not warnings:
        warnings.append("The available evidence did not match any candidate strongly enough.")

    if has_symptoms and not has_image and len(case.symptoms) == 1:
        warnings.append("A single symptom is weak evidence; add more observations if possible.")

    # 6. Explanation.
    explanation: list[str] = []
    if case.crop:
        explanation.append(
            f"Crop filter: {case.crop} ({len(entries)} candidate classes on this host)."
        )
    if has_image:
        top_image = max(q, key=q.get)
        explanation.append(
            f"Image: {_label(kb[top_image])} at {q1:.2f} "
            f"(margin {margin:.2f}, entropy {entropy:.2f}, temperature {temperature:.2f})."
        )
    if has_symptoms:
        matched_text = ", ".join(_symptom_label(s) for s in sorted(top.matched_symptoms))
        explanation.append(
            f"Symptoms: best weighted match {top.symptom_score:.2f} for {_label(top_entry)}"
            + (f" ({matched_text})." if matched_text else ".")
        )
    if case.environment:
        parts = []
        if "humidity" in case.environment:
            parts.append(f"{case.environment['humidity']} humidity")
        if "temperature_c" in case.environment:
            parts.append(f"{case.environment['temperature_c']:.0f} C")
        explanation.append("Environment: " + ", ".join(parts) + ".")
    if second is not None:
        explanation.append(
            f"Combined evidence: {_label(top_entry)} {top.score:.2f}, "
            f"next {_label(kb[second.class_name])} {second.score:.2f}."
        )
    if status is Status.CONFIDENT:
        explanation.append(
            "Decision: confident - the leading candidate clears the confidence gate and "
            f"leads by {score_margin:.2f}."
        )
    elif status is Status.DIFFERENTIAL:
        explanation.append(
            "Decision: differential - the leading candidates are too close, or the image "
            "confidence is below the gate. Compare the distinguishing features."
        )
    else:
        explanation.append("Decision: inconclusive - the evidence does not support a safe answer.")

    evidence = [
        Evidence(
            source="image" if has_image else "symptom",
            detail=(
                f"top-1 {q1:.2f}, margin {margin:.2f}, entropy {entropy:.2f}"
                if has_image
                else f"coverage {top.symptom_score:.2f}"
            ),
            candidate=top.class_name,
        )
    ]
    if has_symptoms and has_image:
        evidence.append(
            Evidence(
                source="symptom",
                detail=f"coverage {top.symptom_score:.2f}",
                candidate=top.class_name,
            )
        )
    if case.environment:
        evidence.append(
            Evidence(
                source="environment",
                detail=f"match {top.environment_score:.2f}",
                candidate=top.class_name,
            )
        )
    evidence.append(Evidence(source="decision", detail=status.value))

    recommendations = recommend_mod.build(top, status, candidates, kb)

    return Diagnosis(
        status=status,
        primary=top,
        candidates=candidates[:5],
        differential=differential,
        explanation=explanation,
        evidence=evidence,
        recommendations=recommendations,
        warnings=warnings,
        confidence=top.score,
    )


def _empty_result(message: str, warnings: list[str]) -> Diagnosis:
    return Diagnosis(
        status=Status.INCONCLUSIVE,
        primary=None,
        candidates=[],
        differential=[],
        explanation=[message],
        evidence=[Evidence(source="decision", detail=Status.INCONCLUSIVE.value)],
        recommendations=recommend_mod.build(None, Status.INCONCLUSIVE, [], knowledge.load_kb()),
        warnings=warnings,
        confidence=0.0,
    )
