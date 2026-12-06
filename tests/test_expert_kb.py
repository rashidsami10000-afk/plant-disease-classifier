"""Completeness and safety checks for the bundled knowledge base."""

import json
import re
from pathlib import Path

from plant_disease.config import ARTIFACTS_DIR
from plant_disease.expert import load_kb, load_symptom_vocabulary

DATA = Path(__file__).resolve().parents[1] / "src" / "plant_disease" / "expert" / "data"

DOSAGE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ml|g|kg|oz|lb|l|tsp|tbsp)\b"
    r"(?:\s*(?:/|per)\s*(?:l|ha|acre|100|gal|gallon))?",
    re.I,
)


def test_every_classifier_class_has_one_entry():
    classes = set(json.loads((ARTIFACTS_DIR / "model_meta.json").read_text())["classes"])
    kb = load_kb()
    assert len(kb) == 38
    assert set(kb) == classes


def test_required_fields_present():
    required = {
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
    }
    for name, entry in load_kb().items():
        assert required <= set(entry), name
        assert entry["class_name"] == name
        assert set(entry["management"]) >= {
            "cultural",
            "biological",
            "chemical",
            "prevention",
            "monitoring",
        }


def test_sources_are_real_extension_hosts():
    allowed = {
        "plantvillage.psu.edu",
        "vegetablemdonline.ppath.cornell.edu",
        "cropprotectionnetwork.org",
        "ipm.ucanr.edu",
        "canr.msu.edu",
        "hgic.clemson.edu",
    }
    for name, entry in load_kb().items():
        assert entry["sources"], name
        for source in entry["sources"]:
            url = source["url"]
            assert url.startswith("https://"), (name, url)
            assert url.split("/")[2].lower().removeprefix("www.") in allowed, (name, url)


def test_symptoms_reference_the_vocabulary():
    vocabulary = load_symptom_vocabulary()
    assert len(vocabulary) >= 35
    for sid, item in vocabulary.items():
        assert item["label"] and item["parts"] and isinstance(item["synonyms"], list), sid

    for name, entry in load_kb().items():
        for symptom in entry["symptoms"]:
            assert symptom["id"] in vocabulary, (name, symptom["id"])
            assert 0 < symptom["weight"] <= 1


def test_lookalikes_resolve_to_real_classes():
    kb = load_kb()
    for name, entry in kb.items():
        for link in entry["lookalikes"]:
            assert link["class_name"] in kb, (name, link["class_name"])
            assert link["class_name"] != name
            assert link["distinguishing"].strip(), (name, link["class_name"])


def test_healthy_entries_have_no_chemicals():
    for name, entry in load_kb().items():
        if entry["pathogen"]["type"] == "none":
            assert entry["symptoms"] == [], name
            assert entry["management"]["chemical"] == [], name


def test_no_dosages_anywhere():
    for name, entry in load_kb().items():
        blob = json.dumps(entry["management"])
        assert not DOSAGE.search(blob), name
