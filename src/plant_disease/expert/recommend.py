"""Turn a diagnosis into safe, structured management advice."""

from __future__ import annotations

from .schema import Candidate, Recommendation, Status

DISCLAIMER = (
    "Educational decision support only. Not a substitute for a laboratory test or your "
    "local extension service. Pesticides must be used according to the product label and "
    "local regulations."
)
LABEL_NOTE = "Follow the product label and local regulations."

GENERAL_IPM = [
    "Remove and destroy severely affected leaves or plants.",
    "Improve airflow by spacing plants and avoiding overhead watering.",
    "Clean tools and hands between plants to limit spread.",
]
GENERAL_PREVENTION = [
    "Use clean seed or transplants and rotate crops where practical.",
    "Water at the base in the morning so foliage dries quickly.",
]
GENERAL_MONITORING = [
    "Check new growth and the underside of leaves every few days.",
    "Photograph affected tissue and note whether symptoms are spreading.",
]


def _merge(groups: list[list[str]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


def _chemicals(raw: list) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, str):
            out.append({"active_ingredient": item, "note": LABEL_NOTE})
        else:
            entry = dict(item)
            entry.setdefault("note", LABEL_NOTE)
            out.append(entry)
    return out


def build(
    primary: Candidate | None,
    status: Status,
    candidates: list[Candidate],
    kb: dict[str, dict],
) -> Recommendation:
    if primary is None or status is Status.INCONCLUSIVE:
        return Recommendation(
            cultural=list(GENERAL_IPM),
            prevention=list(GENERAL_PREVENTION),
            monitoring=list(GENERAL_MONITORING),
            disclaimer=DISCLAIMER
            + " The evidence was not strong enough for a specific recommendation.",
        )

    entry = kb[primary.class_name]
    management = entry.get("management", {})
    pathogen_type = entry.get("pathogen", {}).get("type", "")

    if pathogen_type == "none":
        return Recommendation(
            cultural=management.get("cultural", [])
            or ["Keep the canopy open and avoid overhead irrigation."],
            biological=[],
            chemical=[],
            prevention=management.get("prevention", []) or list(GENERAL_PREVENTION),
            monitoring=management.get("monitoring", []) or list(GENERAL_MONITORING),
            disclaimer=DISCLAIMER,
        )

    if status is Status.CONFIDENT:
        return Recommendation(
            cultural=management.get("cultural", []) or list(GENERAL_IPM),
            biological=management.get("biological", []),
            chemical=_chemicals(management.get("chemical", [])),
            prevention=management.get("prevention", []) or list(GENERAL_PREVENTION),
            monitoring=management.get("monitoring", []) or list(GENERAL_MONITORING),
            disclaimer=DISCLAIMER,
        )

    # Differential: share the low-risk measures, withhold chemicals until confirmed.
    selected = candidates[:2]
    cultural = _merge(
        [kb[c.class_name].get("management", {}).get("cultural", []) for c in selected]
    )
    prevention = _merge(
        [kb[c.class_name].get("management", {}).get("prevention", []) for c in selected]
    )
    monitoring = _merge(
        [kb[c.class_name].get("management", {}).get("monitoring", []) for c in selected]
    )
    return Recommendation(
        cultural=cultural or list(GENERAL_IPM),
        prevention=prevention or list(GENERAL_PREVENTION),
        monitoring=["Confirm which of the listed conditions matches before treating."]
        + (monitoring or list(GENERAL_MONITORING)),
        disclaimer=DISCLAIMER
        + " No chemical treatment is suggested until the diagnosis is confirmed.",
    )
