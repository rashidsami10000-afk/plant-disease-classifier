"""Run the expert-system diagnosis from the command line.

Examples:
    python scripts/run_expert.py --crop Tomato --symptom concentric_rings --symptom yellow_halo
    python scripts/run_expert.py --image leaf.jpg --crop Tomato
    python scripts/run_expert.py --crop Potato --symptom water_soaked_lesions --json

The image path uses the trained checkpoint in ``artifacts/``. Symptom-only cases
do not need the model or the dataset.
"""

from __future__ import annotations

import argparse
import json
import sys

from plant_disease.config import ARTIFACTS_DIR
from plant_disease.expert import (
    HUMIDITY_LEVELS,
    Case,
    diagnose,
    load_symptom_vocabulary,
    render_text,
    symptoms_for_host,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image", help="path to a leaf photo")
    parser.add_argument("--crop", help="crop name, for example Tomato")
    parser.add_argument(
        "--symptom",
        action="append",
        default=[],
        metavar="ID",
        help="observed symptom id (repeatable)",
    )
    parser.add_argument("--humidity", choices=HUMIDITY_LEVELS)
    parser.add_argument("--temperature", type=float, help="air temperature in Celsius")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a report")
    parser.add_argument(
        "--list-symptoms",
        action="store_true",
        help="list symptom ids for --crop (or all) and exit",
    )
    return parser.parse_args()


def image_probabilities(path: str) -> dict[str, float]:
    from PIL import Image

    from plant_disease.inference import load_model, predict_image

    model, meta = load_model(ARTIFACTS_DIR)
    _, _, probs = predict_image(model, Image.open(path), meta)
    return {name: float(value) for name, value in zip(meta["classes"], probs)}


def main() -> int:
    args = parse_args()

    if args.list_symptoms:
        vocabulary = load_symptom_vocabulary()
        ids = symptoms_for_host(args.crop) if args.crop else sorted(vocabulary)
        for sid in ids:
            print(f"{sid:32} {vocabulary[sid]['label']}")
        return 0

    environment: dict[str, object] = {}
    if args.humidity:
        environment["humidity"] = args.humidity
    if args.temperature is not None:
        environment["temperature_c"] = args.temperature

    try:
        case = Case(
            crop=args.crop,
            image_probs=image_probabilities(args.image) if args.image else None,
            symptoms=set(args.symptom),
            environment=environment,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        result = diagnose(case)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(render_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
