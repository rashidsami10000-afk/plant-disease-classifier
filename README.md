# Plant leaf disease classifier

A PyTorch image classifier for the 38 PlantVillage leaf conditions, plus the pipeline
around it: dataset download, leakage and duplicate auditing, a measured baseline, training,
evaluation and reloadable weights.

**Test accuracy: 96.72%** (10,704 held-out images, flip TTA) · **macro-F1 0.959**.

![Confusion matrix on the test set](assets/confusion_matrix.png)

## Results

| Model | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Majority class | 10.1% | 0.026 | - | - |
| Linear (32px) | 66.9% | 0.570 | - | - |
| MobileNetV3-S, single view | 96.98% | 0.9665 | 96.51% | 0.9594 |
| MobileNetV3-S, flip TTA | 97.14% | 0.9666 | **96.72%** | **0.9592** |

The CNN is **+30.0 accuracy / +39.7 macro-F1** over the linear baseline on the same
validation split. Accuracy alone flatters this dataset because the largest class is 10% of
the images, so macro-F1 is reported throughout.

The validation/test gap is small (about 0.4 points in either view): the checkpoint was
selected on validation, and the test split is used once, at the end. Flip TTA nudges
accuracy up but leaves macro-F1 essentially flat, so the gain is real but modest. TTA
validation was measured separately on the same checkpoint; the notebook reports single-view
validation next to both test views.

## Data

PlantVillage colour images: **54,305 JPEGs**, **38 classes**, class sizes from 152
(`Potato___healthy`) to 5,507 (`Orange___Haunglongbing`), a **36.2x** imbalance.

The published `color_train.txt` / `color_test.txt` split is used rather than a homemade
one, so the test number is comparable to other reports. A stratified 15% validation set is
carved out of the published **training** portion only.

Two checks run before any training:

**Leaf leakage.** Filenames carry the original leaf id after `___`. Ten leaf ids appear in
two splits, and all ten are byte-identical copies of the same file. The validation/test
copy is dropped, keeping one image per leaf: leakage goes from 10 to **0**.

**Exact duplicates.** An MD5 audit over all 54k files finds **11 duplicate groups** after
cleaning (`duplicate_files = 11`). Every one sits inside a single split and a single class
(9 in train, 2 in test), so none can inflate the score. **No image appears in more than one
split.**

| Split | Images |
|---|---|
| Train | 37,058 |
| Validation | 6,533 |
| Test | 10,704 |

## Approach

**Model.** ImageNet-pretrained MobileNetV3-Small at 160x160, 1,556,806 parameters. The
architecture was chosen by measurement on this CPU: MobileNetV3-Large at 160px runs at
about 20 images/s (30 min/epoch), while Small runs at about 53 images/s and loses little on
a dataset this clean.

**Stage 1, frozen backbone.** Only the classifier head trains (629,798 parameters) for five
epochs with a cosine schedule at lr 1.2e-3. Frozen layers also have their BatchNorm
statistics frozen; left in training mode they drift towards leaf statistics and quietly
corrupt the pretrained features.

**Stage 2, fine-tune ablation.** The last two blocks are unfrozen (980,342 trainable
parameters) and trained at lr 2e-5 with BatchNorm still frozen and label smoothing 0.05.
This **did not help**: validation accuracy fell from 97.0% to 95.6% and macro-F1 dropped
with it, consistent with the rare classes losing ground. Both stages share one "best
validation" checkpoint, so the final model keeps the stage-1 weights. The fine-tune is
reported as a negative result rather than hidden.

**Loss.** Inverse-frequency class weights computed from the training split only (0.253 to
9.561).

## Where it fails

The ten weakest classes on the test split:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Corn / Cercospora leaf spot | 0.775 | 0.869 | 0.819 | 107 |
| Potato / healthy | 0.829 | 0.906 | 0.866 | 32 |
| Tomato / Early blight | 0.899 | 0.870 | 0.884 | 215 |
| Tomato / Target spot | 0.868 | 0.917 | 0.892 | 288 |
| Corn / Northern leaf blight | 0.919 | 0.877 | 0.898 | 220 |
| Tomato / Septoria leaf spot | 0.952 | 0.875 | 0.912 | 337 |
| Tomato / Spider mites | 0.895 | 0.931 | 0.913 | 320 |
| Pepper / Bacterial spot | 0.939 | 0.928 | 0.933 | 166 |
| Tomato / Leaf mold | 0.922 | 0.965 | 0.943 | 172 |
| Tomato / Late blight | 0.939 | 0.949 | 0.944 | 372 |

Only one class reaches F1 = 1.0, but the tail is short: the remaining 28 classes sit at or
above 0.944. Two failure patterns dominate. The tomato diseases bleed into each other —
Septoria leaf spot is confused with bacterial spot, leaf mold and early blight, while target
spot and spider mites go both ways. Those lesions overlap at 160px. Separately, healthy
leaves of different species get confused with each other; Soybean healthy → Pepper healthy
is the single most common validation error, which is what happens when the disease cue is
absent and the model is left with background and leaf shape.

## Layout

```
plant-disease-classifier/
├── src/plant_disease/
│   ├── config.py        # paths, seed, image size, normalisation
│   ├── data.py          # indexing, splits, leakage/duplicate audit, loaders
│   ├── model.py         # MobileNetV3 build/freeze/unfreeze
│   ├── train.py         # training loop, early stopping, checkpointing
│   ├── evaluate.py      # prediction, flip TTA, per-class and confusion helpers
│   └── inference.py     # load a saved model and predict one image
├── scripts/
│   ├── download_data.py # fetch the 54k images and the published split
│   └── train.py         # two-stage training CLI
├── tests/               # 15 pytest tests over data, model, training and inference
├── notebooks/
│   └── plant_disease_classification.ipynb
├── assets/              # figures generated by the notebook
├── artifacts/           # plant_model.pt + model_meta.json
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## Quickstart

```bash
git clone git@github.com:rashidsami10000-afk/plant-disease-classifier.git
cd plant-disease-classifier
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
```

Fetch the data (about 821 MB) and the published split:

```bash
python scripts/download_data.py --workers 24
```

Train from scratch:

```bash
python scripts/train.py --stage1-epochs 5 --stage2-epochs 3
```

Run the tests:

```bash
pytest
```

## Inference

```python
from PIL import Image

from plant_disease.inference import load_model, predict_image

model, meta = load_model("artifacts")
label, confidence, probs = predict_image(model, Image.open("leaf.jpg"), meta)
print(f"{label}  {confidence:.2%}")
```

`artifacts/model_meta.json` carries the inference contract: architecture, input size,
normalisation and class order.

## Reproducing the notebook

The notebook was executed end to end on a CPU-only machine (12 logical cores, Python 3.12).
The full run, including the linear baseline, the 54k-file hash audit and training, takes
roughly 45 minutes. Seeds are fixed in `src/plant_disease/config.py`.

## Limitations

PlantVillage is lab photography: one leaf, a uniform background, controlled lighting. A
score above 95% here is expected and says more about the dataset than the model. Field
images with soil, shadows, occlusion and multiple leaves are substantially harder.

The model always returns one of the 38 known classes. It has no "unknown" option and should
not be used as a diagnostic tool; it is a benchmark, not agronomy advice.

## License

MIT. See [LICENSE](LICENSE).
