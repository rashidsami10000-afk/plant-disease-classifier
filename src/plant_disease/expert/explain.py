"""Render a :class:`Diagnosis` as a readable report for the CLI."""

from __future__ import annotations

from .schema import Diagnosis, Status

_STATUS_LABEL = {
    Status.CONFIDENT: "confident diagnosis",
    Status.DIFFERENTIAL: "differential diagnosis",
    Status.INCONCLUSIVE: "inconclusive",
}


def _condition(candidate) -> str:
    return f"{candidate.host} / {candidate.condition}"


def render_text(diagnosis: Diagnosis) -> str:
    lines: list[str] = []
    lines.append(f"Status: {_STATUS_LABEL[diagnosis.status]}")
    if diagnosis.primary is not None:
        lines.append(
            f"Primary: {_condition(diagnosis.primary)} "
            f"(confidence {diagnosis.confidence:.2f})"
        )
    else:
        lines.append("Primary: none")

    if diagnosis.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in diagnosis.warnings)

    lines.append("")
    lines.append("Reasoning:")
    lines.extend(f"  - {step}" for step in diagnosis.explanation)

    if diagnosis.differential:
        lines.append("")
        lines.append("Differential:")
        for item in diagnosis.differential:
            lines.append(f"  - {item.condition}: {item.distinguishing}")

    rec = diagnosis.recommendations
    for title, items in (
        ("Cultural", rec.cultural),
        ("Biological", rec.biological),
        ("Prevention", rec.prevention),
        ("Monitoring", rec.monitoring),
    ):
        if items:
            lines.append("")
            lines.append(f"{title}:")
            lines.extend(f"  - {item}" for item in items)

    if rec.chemical:
        lines.append("")
        lines.append("Chemical options (active ingredients only):")
        for item in rec.chemical:
            lines.append(
                f"  - {item.get('active_ingredient', '')}: {item.get('note', '')}"
            )

    lines.append("")
    lines.append(rec.disclaimer)
    return "\n".join(lines)
