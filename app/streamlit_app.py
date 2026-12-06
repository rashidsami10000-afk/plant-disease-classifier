"""Streamlit demo for the plant-disease expert system.

Run from the repository root:

    streamlit run app/streamlit_app.py

Two entry points share one result panel:

- **Photo**: the CNN classifies a leaf image, then the expert layer explains and
  qualifies the result.
- **Symptoms**: crop, observed symptoms and weather drive the diagnosis without
  an image.

The CNN was trained on lab photographs. The banner in the sidebar is deliberate.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

# Streamlit Community Cloud runs this file directly without installing the
# project, so put the src-layout package on the import path explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st
from PIL import Image

from plant_disease.config import ARTIFACTS_DIR
from plant_disease.expert import (
    HUMIDITY_LEVELS,
    Case,
    Diagnosis,
    Status,
    diagnose,
    hosts,
    load_kb,
    load_symptom_vocabulary,
    symptoms_for_host,
)
from plant_disease.inference import load_model, predict_image

st.set_page_config(page_title="Plant disease expert", page_icon="🌿", layout="wide")

STATUS_STYLE = {
    Status.CONFIDENT: ("success", "Confident"),
    Status.DIFFERENTIAL: ("warning", "Differential"),
    Status.INCONCLUSIVE: ("error", "Inconclusive"),
}


@st.cache_resource(show_spinner=False)
def load_classifier():
    model, meta = load_model(ARTIFACTS_DIR)
    return model, meta


@st.cache_data(show_spinner=False)
def symptom_catalogue():
    return load_symptom_vocabulary()


@st.cache_data(show_spinner=False)
def kb_conditions():
    return {name: f"{entry['host']} — {entry['condition']}" for name, entry in load_kb().items()}


def render_result(result: Diagnosis) -> None:
    kind, label = STATUS_STYLE[result.status]
    getattr(st, kind)(f"**{label} diagnosis**")

    if result.primary is not None:
        left, right = st.columns([3, 1])
        with left:
            st.subheader(f"{result.primary.host} — {result.primary.condition}")
        with right:
            st.metric("Confidence", f"{result.confidence:.0%}")
        st.caption(
            f"Pathogen type: {load_kb()[result.primary.class_name]['pathogen']['type']} · "
            f"severity: {load_kb()[result.primary.class_name]['severity']}"
        )
    else:
        st.subheader("No specific diagnosis")

    for warning in result.warnings:
        st.warning(warning)

    with st.expander("Why this diagnosis", expanded=True):
        for line in result.explanation:
            st.markdown(f"- {line}")
        if result.evidence:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"source": e.source, "detail": e.detail, "candidate": e.candidate or ""}
                        for e in result.evidence
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    if result.candidates:
        st.markdown("**Ranked candidates**")
        table = pd.DataFrame(
            [
                {
                    "condition": f"{c.host} — {c.condition}",
                    "combined": round(c.score, 3),
                    "image": round(c.image_score, 3),
                    "symptoms": round(c.symptom_score, 3),
                    "environment": round(c.environment_score, 3),
                }
                for c in result.candidates
            ]
        )
        st.dataframe(table, use_container_width=True, hide_index=True)

        chart = table.set_index("condition")[["combined"]]
        st.bar_chart(chart, horizontal=True)

    if result.differential:
        st.markdown("**What else it could be**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"condition": item.condition, "why it differs": item.distinguishing}
                    for item in result.differential
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("**Management**")
    rec = result.recommendations
    tabs = st.tabs(["Cultural", "Biological", "Chemical", "Prevention", "Monitoring"])
    with tabs[0]:
        _bullets(rec.cultural)
    with tabs[1]:
        _bullets(rec.biological)
    with tabs[2]:
        if rec.chemical:
            st.dataframe(
                pd.DataFrame(rec.chemical).rename(
                    columns={"active_ingredient": "active ingredient", "note": "note"}
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Active ingredients only. No rates or dosages are given.")
        else:
            st.info("No chemical option is suggested for this outcome.")
    with tabs[3]:
        _bullets(rec.prevention)
    with tabs[4]:
        _bullets(rec.monitoring)

    st.info(rec.disclaimer)


def _bullets(items: list[str]) -> None:
    if not items:
        st.write("No specific items.")
        return
    for item in items:
        st.markdown(f"- {item}")


def image_case(uploaded, crop: str | None) -> Case:
    model, meta = load_classifier()
    _, _, probs = predict_image(model, Image.open(uploaded), meta)
    probabilities = {name: float(p) for name, p in zip(meta["classes"], probs)}

    top = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)[:5]
    st.markdown("**Classifier output**")
    st.dataframe(
        pd.DataFrame(
            [
                {"condition": kb_conditions()[name], "probability": round(p, 3)}
                for name, p in top
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    return Case(crop=crop or None, image_probs=probabilities)


def symptom_questionnaire(crop: str) -> set[str]:
    vocabulary = symptom_catalogue()
    groups: dict[str, list[str]] = defaultdict(list)
    for sid in symptoms_for_host(crop):
        part = vocabulary[sid]["parts"][0]
        groups[part].append(sid)

    selected: set[str] = set()
    order = ["leaf", "stem", "fruit", "root", "whole plant"]
    parts = [p for p in order if p in groups] + [p for p in groups if p not in order]

    columns = st.columns(2)
    for index, part in enumerate(parts):
        with columns[index % 2].expander(part.capitalize(), expanded=part == "leaf"):
            for sid in sorted(groups[part], key=lambda s: vocabulary[s]["label"]):
                label = vocabulary[sid]["label"]
                if st.checkbox(label, key=f"symptom_{crop}_{sid}"):
                    selected.add(sid)
    return selected


def main() -> None:
    st.title("🌿 Plant disease expert")
    st.caption(
        "A MobileNetV3 classifier plus a curated knowledge base: transparent evidence, "
        "a differential diagnosis and non-prescriptive management advice."
    )

    with st.sidebar:
        st.header("About")
        st.write(
            "The image model was trained on **PlantVillage lab photographs**. Field photos "
            "with soil, shadows and multiple leaves are much harder — treat image output "
            "as one piece of evidence, not a verdict."
        )
        st.write(
            "Chemical advice lists **active ingredients only**. Always follow the product "
            "label and local regulations."
        )
        st.divider()
        st.caption(
            "Educational decision support. Confirm with a laboratory test or your local "
            "extension service before acting."
        )

    available = (ARTIFACTS_DIR / "plant_model.pt").exists() and (
        ARTIFACTS_DIR / "model_meta.json"
    ).exists()
    if not available:
        st.error(
            f"No trained checkpoint found in `{ARTIFACTS_DIR}`. Run the training script "
            "or the notebook first; symptom-only diagnosis still works."
        )

    photo_tab, symptom_tab = st.tabs(["📷 Photo", "📝 Symptoms"])

    with photo_tab:
        uploaded = st.file_uploader("Leaf photograph", type=["jpg", "jpeg", "png"])
        crop = st.selectbox("Crop (optional)", ["Not sure", *hosts()], key="photo_crop")
        if uploaded is not None:
            st.image(uploaded, caption="Uploaded leaf", width=320)
        if st.button("Analyze photo", type="primary", disabled=not available):
            if uploaded is None:
                st.warning("Upload a leaf photo first.")
            else:
                with st.spinner("Classifying and reasoning…"):
                    try:
                        case = image_case(uploaded, None if crop == "Not sure" else crop)
                        st.session_state["result"] = diagnose(case)
                    except Exception as exc:  # surface a readable message in the UI
                        st.error(f"Could not analyze the photo: {exc}")

    with symptom_tab:
        crop = st.selectbox("Crop", hosts(), index=hosts().index("Tomato"))
        symptoms = symptom_questionnaire(crop)
        left, right = st.columns(2)
        with left:
            humidity = st.selectbox("Humidity", HUMIDITY_LEVELS, index=2)
        with right:
            temperature = st.slider("Temperature (°C)", 0, 40, 22)

        if st.button("Diagnose from symptoms", type="primary"):
            if not symptoms:
                st.warning("Select at least one symptom. With no evidence the result is inconclusive.")
            else:
                with st.spinner("Applying rules…"):
                    st.session_state["result"] = diagnose(
                        Case(
                            crop=crop,
                            symptoms=symptoms,
                            environment={"humidity": humidity, "temperature_c": temperature},
                        )
                    )

    result = st.session_state.get("result")
    if result is not None:
        st.divider()
        render_result(result)
    else:
        st.divider()
        st.info("Choose a tab, supply evidence and run a diagnosis to see the result here.")


if __name__ == "__main__":
    main()
