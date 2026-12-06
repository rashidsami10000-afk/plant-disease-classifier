"""Differential-diagnosis construction."""

from plant_disease.expert import Case, Status, diagnose, load_kb
from plant_disease.expert import differential


def test_build_uses_kb_distinguishing_text():
    kb = load_kb()
    result = diagnose(
        Case(crop="Tomato", symptoms={"concentric_rings", "brown_lesions", "yellow_halo"})
    )
    assert result.primary is not None
    assert result.differential
    for item in result.differential:
        assert item.distinguishing
        assert item.class_name in kb
    recorded = {link["class_name"] for link in kb[result.primary.class_name]["lookalikes"]}
    assert any(item.class_name in recorded for item in result.differential)


def test_ambiguous_lookalikes_both_appear():
    result = diagnose(
        Case(
            image_probs={
                "Tomato___Early_blight": 0.44,
                "Tomato___Late_blight": 0.43,
                "Tomato___Septoria_leaf_spot": 0.13,
            }
        )
    )
    assert result.status is Status.DIFFERENTIAL
    names = {item.class_name for item in result.differential}
    runner_up = result.candidates[1].class_name
    assert runner_up in names


def test_fallback_text_when_no_lookalike_is_recorded():
    kb = load_kb()
    primary = kb["Tomato___Late_blight"]
    alternative = diagnose(
        Case(image_probs={"Tomato___Late_blight": 0.5, "Grape___Black_rot": 0.45})
    ).candidates[1]
    out = differential.build(primary, [alternative], kb)
    assert out
    assert out[0].distinguishing.strip()
