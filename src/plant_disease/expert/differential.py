"""Pick the alternatives that belong in a differential diagnosis."""

from __future__ import annotations

from .schema import Candidate, Lookalike

FALLBACK = (
    "Compare lesion shape, colour and the plant part affected; both are plausible "
    "from the evidence available."
)


def build(
    primary_entry: dict,
    alternatives: list[Candidate],
    kb: dict[str, dict],
    window: float = 0.12,
    limit: int = 3,
) -> list[Lookalike]:
    """Return up to ``limit`` alternatives, preferring ones close to the primary.

    The distinguishing text comes from the primary entry's ``lookalikes`` list, then
    from the alternative's list in reverse, and finally from a neutral fallback.
    """
    if not alternatives:
        return []

    # Prefer alternatives whose score is within ``window`` of the best alternative;
    # always keep at least the runner-up so a differential is never empty.
    cutoff = alternatives[0].score - window
    selected = [c for c in alternatives if c.score >= cutoff][:limit]
    if not selected:
        selected = alternatives[:1]

    primary_lookalikes = {
        item["class_name"]: item.get("distinguishing", "")
        for item in primary_entry.get("lookalikes", [])
    }

    out: list[Lookalike] = []
    for alt in selected:
        text = primary_lookalikes.get(alt.class_name, "")
        if not text:
            for item in kb.get(alt.class_name, {}).get("lookalikes", []):
                if item.get("class_name") == primary_entry.get("class_name"):
                    text = item.get("distinguishing", "")
                    break
        out.append(
            Lookalike(
                class_name=alt.class_name,
                condition=alt.condition,
                distinguishing=text or FALLBACK,
            )
        )
    return out
