"""Behaviour of the expert inference engine and its confidence gate."""

from plant_disease.expert import Case, Status, diagnose

LATE_BLIGHT = "Tomato___Late_blight"
EARLY_BLIGHT = "Tomato___Early_blight"
SEPTORIA = "Tomato___Septoria_leaf_spot"
TOMATO_HEALTHY = "Tomato___healthy"
PEPPER_SPOT = "Pepper,_bell___Bacterial_spot"


def test_no_evidence_is_inconclusive():
    result = diagnose(Case())
    assert result.status is Status.INCONCLUSIVE
    assert result.primary is None
    assert "No image and no symptoms" in result.explanation[0]


def test_crop_only_is_not_forced_to_healthy():
    result = diagnose(Case(crop="Tomato"))
    assert result.status is Status.INCONCLUSIVE
    assert result.primary is None


def test_symptom_only_confident_diagnosis():
    result = diagnose(
        Case(
            crop="Potato",
            symptoms={"water_soaked_lesions", "white_mold_underside", "large_necrotic_lesions"},
            environment={"humidity": "high", "temperature_c": 20},
        )
    )
    assert result.status is Status.CONFIDENT
    assert result.primary.class_name == "Potato___Late_blight"


def test_image_only_confident_diagnosis():
    result = diagnose(
        Case(
            image_probs={
                LATE_BLIGHT: 0.90,
                EARLY_BLIGHT: 0.04,
                SEPTORIA: 0.03,
                TOMATO_HEALTHY: 0.03,
            }
        )
    )
    assert result.status is Status.CONFIDENT
    assert result.primary.class_name == LATE_BLIGHT
    assert result.recommendations.chemical


def test_close_image_probabilities_give_a_differential():
    result = diagnose(
        Case(image_probs={EARLY_BLIGHT: 0.40, LATE_BLIGHT: 0.38, SEPTORIA: 0.10})
    )
    assert result.status is Status.DIFFERENTIAL
    assert result.primary.class_name in {EARLY_BLIGHT, LATE_BLIGHT}
    assert result.differential


def test_crop_filter_removes_other_hosts():
    result = diagnose(
        Case(crop="Potato", symptoms={"concentric_rings", "brown_lesions"})
    )
    assert all(c.host == "Potato" for c in result.candidates)


def test_conflicting_crop_and_image_warns_but_keeps_both():
    result = diagnose(
        Case(crop="Tomato", image_probs={PEPPER_SPOT: 0.9, LATE_BLIGHT: 0.05})
    )
    assert any("Conflicting evidence" in w for w in result.warnings)
    assert any(c.class_name == PEPPER_SPOT for c in result.candidates)


def test_healthy_result_has_no_chemicals():
    result = diagnose(
        Case(image_probs={TOMATO_HEALTHY: 0.95, LATE_BLIGHT: 0.02, SEPTORIA: 0.03})
    )
    assert result.primary.class_name == TOMATO_HEALTHY
    assert result.recommendations.chemical == []


def test_differential_withholds_chemicals():
    result = diagnose(
        Case(crop="Tomato", symptoms={"brown_lesions", "concentric_rings", "yellow_halo"})
    )
    assert result.status is Status.DIFFERENTIAL
    assert result.recommendations.chemical == []


def test_deterministic_for_a_fixed_case():
    case = Case(
        crop="Tomato",
        image_probs={LATE_BLIGHT: 0.55, EARLY_BLIGHT: 0.30, SEPTORIA: 0.15},
        symptoms={"water_soaked_lesions", "white_mold_underside"},
        environment={"humidity": "high", "temperature_c": 18},
    )
    first = diagnose(case).as_dict()
    second = diagnose(case).as_dict()
    assert first == second


def test_disclaimer_always_present():
    for case in (
        Case(),
        Case(crop="Tomato", symptoms={"necrotic_spots"}),
        Case(image_probs={TOMATO_HEALTHY: 0.9, LATE_BLIGHT: 0.1}),
    ):
        result = diagnose(case)
        assert "Educational decision support only" in result.recommendations.disclaimer
