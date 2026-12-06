"""Validate the bundled expert knowledge base.

Checks that every classifier class has exactly one entry, that the controlled
symptom vocabulary and lookalike links resolve, that citations point at known
extension hosts, and that no pesticide rate or dosage slipped in.

Exit code 0 means the KB is consistent; 1 means at least one problem.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from plant_disease.config import ARTIFACTS_DIR

DATA = Path(__file__).resolve().parents[1] / "src" / "plant_disease" / "expert" / "data"
ALLOWED_DOMAINS = {
    "plantvillage.psu.edu",
    "vegetablemdonline.ppath.cornell.edu",
    "cropprotectionnetwork.org",
    "ipm.ucanr.edu",
    "canr.msu.edu",
    "hgic.clemson.edu",
}
DOSAGE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ml|millilit(?:er|re)s?|g|grams?|kg|oz|ounces?|lb|pounds?|"
    r"l|lit(?:er|re)s?|tsp|tbsp|fl\s*oz)\b"
    r"(?:\s*(?:/|per)\s*(?:l|lit(?:er|re)|ha|hectare|acre|100|gal|gallon))?",
    re.I,
)
REQUIRED = (
    "class_name",
    "host",
    "condition",
    "pathogen",
    "severity",
    "symptoms",
    "favorable",
    "lookalikes",
    "management",
    "sources",
)
MANAGEMENT_KEYS = ("cultural", "biological", "chemical", "prevention", "monitoring")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    problems: list[str] = []

    meta_path = ARTIFACTS_DIR / "model_meta.json"
    if not meta_path.exists():
        print(f"missing {meta_path}", file=sys.stderr)
        return 1
    expected = set(load(meta_path)["classes"])

    entries = load(DATA / "diseases.json")
    vocabulary = load(DATA / "symptoms.json")

    names = [entry.get("class_name") for entry in entries]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        problems.append(f"duplicate class names: {sorted(duplicates)}")

    missing = expected - set(names)
    extra = set(names) - expected
    if missing:
        problems.append(f"classes without a KB entry: {sorted(missing)}")
    if extra:
        problems.append(f"KB entries that are not classifier classes: {sorted(extra)}")

    symptom_refs = 0
    lookalike_refs = 0
    source_count = 0
    chemical_count = 0

    for entry in entries:
        name = entry.get("class_name", "<unnamed>")
        for key in REQUIRED:
            if key not in entry:
                problems.append(f"{name}: missing field {key!r}")
        if any(key not in entry for key in REQUIRED):
            continue

        pathogen = entry["pathogen"]
        if not isinstance(pathogen, dict) or "type" not in pathogen or "agent" not in pathogen:
            problems.append(f"{name}: pathogen must contain type and agent")

        if entry["severity"] not in {"none", "low", "moderate", "high"}:
            problems.append(f"{name}: invalid severity {entry['severity']!r}")

        symptoms = entry["symptoms"]
        if not symptoms and pathogen.get("type") != "none":
            problems.append(f"{name}: disease entry has no symptoms")
        for item in symptoms:
            symptom_refs += 1
            sid = item.get("id")
            if sid not in vocabulary:
                problems.append(f"{name}: unknown symptom {sid!r}")
            weight = item.get("weight")
            if not isinstance(weight, (int, float)) or not 0 < weight <= 1:
                problems.append(f"{name}: symptom {sid!r} has invalid weight {weight!r}")

        favourable = entry["favorable"]
        if "humidity" not in favourable or "temperature_c" not in favourable:
            problems.append(f"{name}: favorable must contain humidity and temperature_c")
        else:
            if favourable["humidity"] not in {"low", "moderate", "high"}:
                problems.append(f"{name}: invalid humidity {favourable['humidity']!r}")
            low, high = favourable["temperature_c"]
            if not low < high:
                problems.append(f"{name}: temperature range {favourable['temperature_c']!r}")

        for link in entry["lookalikes"]:
            lookalike_refs += 1
            if link.get("class_name") not in expected:
                problems.append(f"{name}: unknown lookalike {link.get('class_name')!r}")
            if not str(link.get("distinguishing", "")).strip():
                problems.append(f"{name}: lookalike {link.get('class_name')!r} has no text")

        management = entry["management"]
        for key in MANAGEMENT_KEYS:
            if key not in management:
                problems.append(f"{name}: management missing {key!r}")
        for key in ("cultural", "biological", "prevention", "monitoring"):
            for text in management.get(key, []):
                if DOSAGE.search(text):
                    problems.append(f"{name}: dosage-like text in {key}: {text!r}")
        for item in management.get("chemical", []):
            chemical_count += 1
            text = item if isinstance(item, str) else item.get("active_ingredient", "")
            if not str(text).strip():
                problems.append(f"{name}: empty chemical active ingredient")
            if DOSAGE.search(json.dumps(item)):
                problems.append(f"{name}: dosage-like chemical entry {item!r}")

        sources = entry["sources"]
        if not sources:
            problems.append(f"{name}: no sources")
        for source in sources:
            source_count += 1
            url = str(source.get("url", ""))
            if not url.startswith("https://"):
                problems.append(f"{name}: source is not https: {url!r}")
                continue
            domain = url.split("/")[2].lower().removeprefix("www.")
            if domain not in ALLOWED_DOMAINS:
                problems.append(f"{name}: source domain not allowlisted: {domain}")

    for sid, item in vocabulary.items():
        for key in ("label", "parts", "synonyms"):
            if key not in item:
                problems.append(f"symptom {sid!r}: missing {key!r}")

    print(f"entries          : {len(entries)} / {len(expected)} classes")
    print(f"symptom terms    : {len(vocabulary)}")
    print(f"symptom refs     : {symptom_refs}")
    print(f"lookalike links  : {lookalike_refs}")
    print(f"sources          : {source_count}")
    print(f"chemical options : {chemical_count}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("\nKB is consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
