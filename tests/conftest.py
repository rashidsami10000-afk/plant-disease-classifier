from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def fake_dataset(tmp_path):
    """Tiny folder tree: 3 classes x 10 images, two images per leaf id.

    Filenames carry a unique prefix so nothing is overwritten, while the part after
    ``___`` repeats for every pair so the leaf-leakage check has something to find.
    """
    root = tmp_path / "color"
    layout = {
        "Apple___healthy": 10,
        "Apple___scab": 10,
        "Tomato___healthy": 10,
    }

    for class_idx, (class_name, n) in enumerate(layout.items()):
        folder = root / class_name
        folder.mkdir(parents=True)
        for i in range(n):
            leaf = f"LEAF {class_idx}-{i // 2}"
            name = f"{class_idx}-{i}___{leaf}.JPG"
            # distinct colour per file so the md5 audit sees no duplicates
            colour = (class_idx * 60 + 5, i * 20 + 5, (i * 7 + class_idx) % 200 + 30)
            Image.new("RGB", (32, 32), color=colour).save(folder / name)

    return root
