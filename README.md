# FRESHSCAN AI

## Fruit and Vegetable Recognition and Quality Analysis

A local Streamlit application for fruit and vegetable recognition and visual
quality analysis, including a freshness estimate.

## Current milestone: Steps 8-9 - Model integration and scan history

The app includes Home, AI Scanner, Results, Dashboard, Scan History, and About
screens. The scanner runs the saved recognition and freshness models locally
and stores result metadata in SQLite. Source images are not stored.

## Requirements

- Windows, macOS, or Linux
- Python 3.14 (the current development interpreter) or another Python version
  supported by the installed Streamlit release
- A modern browser

The Lenovo ThinkPad X390's Intel Core i5-8365U and UHD Graphics 620 can run the
local interface. The initial workflow is CPU-first; it does not require CUDA or
an NVIDIA GPU. Model training will be kept small and should use a modest image
dataset and batch size.

## Run locally on Windows

From the project directory in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

If PowerShell blocks environment activation, run the virtual-environment
Python directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

## Project structure

```text
FreshScanAI/
├── app.py
├── .streamlit/
│   └── config.toml
├── src/
│   ├── prepare_data.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── package_models.py
│   ├── inference.py
│   └── history.py
├── tests/
│   ├── test_data_preparation.py
│   ├── test_history.py
│   └── test_inference.py
├── data/
│   ├── datasets/
│   └── manifests/
├── models/
├── requirements.txt
├── README.md
└── .gitignore
```

Datasets, trained models, SQLite databases, and virtual environments are
intentionally excluded from version control. Download the datasets into
`data/datasets/recognition` and `data/datasets/freshness`; do not place them
inside `.venv`.

## Prepare image datasets

### Download datasets from Kaggle

The project uses these Kaggle datasets:

- [Fruits and Vegetables Image Recognition Dataset](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition)
  for recognition.
- [Fruit and Vegetable Disease (Healthy vs Rotten)](https://www.kaggle.com/datasets/muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten)
  for freshness.

Install and authenticate the Kaggle CLI first, following
[Kaggle's API setup instructions](https://www.kaggle.com/docs/api). Then, from
the project directory in PowerShell, download and extract each dataset into its
expected folder:

```powershell
python -m pip install kaggle
kaggle datasets download -d kritikseth/fruit-and-vegetable-image-recognition -p data/datasets/recognition --unzip
kaggle datasets download -d muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten -p data/datasets/freshness --unzip
```

The recognition folder must contain `train`, `validation`, and `test`
subfolders. The freshness dataset may remain inside its extracted
`Fruit And Vegetable Diseases Dataset` subfolder.

### Prepare manifests

After both downloads are extracted, run:

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py
```

The preparation step validates image readability and writes CSV manifests under
`data/manifests/`. It preserves the recognition dataset's existing
train/validation/test split and makes a deterministic, per-class 70/15/15
train/validation/test split for freshness images (seed 42). It also creates
`recognition_augmented.csv` by mapping matching food labels from the freshness
dataset into the recognition categories while keeping each source's original
split. Unreadable images are excluded from the manifests but are not deleted. Use
`load_resized_image()` from `src/prepare_data.py` to convert a source image to
RGB and resize it to 224x224 in memory. No duplicate image files are created,
which avoids consuming additional storage. Training resizes images in memory:
96x96 for the original small-CNN baseline and 128x128 for MobileNetV2.

## Train models

Install the CPU-capable TensorFlow build in the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train models independently:

```powershell
.\.venv\Scripts\python.exe src\train_models.py --task recognition --backbone mobilenetv2
.\.venv\Scripts\python.exe src\train_models.py --task freshness --backbone mobilenetv2
```

To train a recognition candidate with matching photos from both datasets
(including healthy and rotten appearances), run:

```powershell
.\.venv\Scripts\python.exe src\train_models.py --task recognition --backbone mobilenetv2 --include-freshness-domain
```

This saves a separate candidate and evaluates it on held-out images from each
source; it does not overwrite the current recognition model. It only augments
the 11 food categories shared by both datasets.

The defaults are intentionally conservative for a low-powered laptop.
ImageNet-pretrained MobileNetV2 is used as a frozen feature extractor with
128x128 RGB inputs, up to 100 images per class and source per split, batch size 2,
five epochs, and two CPU threads. Frozen MobileNetV2 features are cached in
memory for training, so the laptop does not rerun the full backbone every
epoch. Images are resized as they load, and no image copies are created.
Candidate models and held-out evaluation reports are saved under `models/`.
Override settings with `--image-size`, `--max-per-class`, `--batch-size`,
`--epochs`, or `--cpu-threads` if the laptop has adequate free memory.

The `--backbone small_cnn` option remains available to compare against the
original from-scratch approach. MobileNetV2 may download its small pretrained
weights on the first run.

For recognition, the target classes are food categories. For freshness, images
are sampled within each food-and-condition folder but the target is the binary
condition (Healthy or Rotten); food name is not a freshness class. These are
prototype models, not food-safety classifiers.
Confidence values are not calibrated. Review the saved test metrics before
using a model; do not interpret a prediction as proof that food is safe to eat.

## Evaluate saved models

Re-run evaluation against the deterministic held-out test samples:

```powershell
.\.venv\Scripts\python.exe src\evaluate_models.py
```

The evaluator checks the saved baseline recognition model, both MobileNetV2
recognition candidates, and freshness baseline. It verifies saved metrics and
also evaluates recognition on every held-out rotten-banana image. Results are
written to `models/evaluation_summary.json`. No further model training is
performed by this command.

## Save and verify model bundle metadata

Keras models are saved in `.keras` format under `models/`. After training or
changing a model report, create a manifest with model file hashes, class labels,
input configuration, and held-out metrics:

```powershell
.\.venv\Scripts\python.exe src\package_models.py
```

This writes `models/model_manifest.json`; it records metadata and checksums but
does not copy or duplicate model files.

## Streamlit frontend

The app runs locally at `http://127.0.0.1:8501`. Use the top navigation to
switch between Home, AI Scanner, Results, Dashboard, Scan History, and About.
The dashboard reads saved evaluation reports. The scanner accepts JPG/PNG
images up to 10 MB. Camera access is opt-in: open AI Scanner and select
**Use camera** before the browser camera prompt can appear.

## Model integration and local scan history

The scanner uses `recognition_mobilenetv2.keras` for 36 produce
classes and `freshness_mobilenetv2.keras` for Healthy/Rotten classification.
Food
recognition and freshness are separate predictions; freshness does not
determine the food label. Model labels and input dimensions are read from
`models/model_manifest.json` and checked against the saved model shapes.
Inference is CPU-only. Model scores are not calibrated and must not be treated
as food-safety results.

The interface uses a white page with softly shadowed white cards, a warm
botanical accent, quick photo upload, compact scan-history cards, and
responsive layouts. The app forces Streamlit's light theme to keep the page
white even when the operating system or browser prefers dark mode. The results
page shows the input image, separate model estimates, and alternate food
suggestions. The app uses a horizontal top navigation instead of the sidebar;
camera capture is not mounted until the user selects **Use camera**.
The results page includes a dynamic explanation of the predicted product,
runner-up recognition class, and separate freshness label. It summarizes model
rankings; it does not claim to identify specific visual evidence. The About
page describes the model workflow, supported labels, photo tips, privacy, and
limitations. Cards and text use stronger theme-aware contrast.

Scan metadata is stored in `data/freshscan_history.sqlite3`. The database
contains labels, model scores, model filenames, and timestamps; it does not
store image files or image bytes. History is local to this machine and has no
account-based access control. Use Scan History to delete individual records
or clear all records.

## Test model integration and database

Run the backend tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The inference test loads both saved models and predicts against a synthetic
image; the database tests use a temporary SQLite file.

The scanner was smoke-tested with a held-out rotten-banana image: the
combined-source model labeled it Banana, the freshness model labeled it
Rotten, and the result appeared in Scan History. The test record was removed;
pre-existing history was left unchanged.

### Initial CPU baseline (20 December 2026)

| Model | Held-out samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Recognition (36 food classes) | 359 | 16.2% | 10.7% |
| Freshness (Healthy / Rotten) | 1,240 | 65.6% | 64.7% |

The from-scratch recognition model is retained for comparison. A MobileNetV2
transfer-learning candidate has since been trained and evaluated.

### Current evaluation checkpoint (21 December 2026)

| Model | Held-out samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Recognition small CNN (36 classes) | 359 | 16.2% | 10.7% |
| Recognition MobileNetV2 (36 classes) | 359 | 94.2% | 94.1% |
| Recognition MobileNetV2 (combined image sources, 36 classes) | 1,379 | 89.8% | 90.8% |
| Freshness small CNN (Healthy / Rotten) | 1,240 | 65.6% | 64.7% |

On the original recognition test split, MobileNetV2 improves accuracy by 78.0
percentage points over the small CNN. The combined-source candidate's overall
score includes freshness-dataset test images, so it is reported separately.
The freshness MobileNetV2 run did not produce a saved candidate; its recorded
result is still the small CNN. Detailed confusion matrices and class metrics
are recorded in the model JSON reports and `models/evaluation_summary.json`.

The combined-source recognition candidate scored 93.6% on the original
recognition test images and 88.4% on the separate freshness-dataset test images.
On all 420 held-out rotten-banana images, it recognized banana in 386 cases
(91.9%) and made no eggplant predictions. The previous recognition model
recognized 142 of 420 correctly (33.8%) and predicted eggplant 96 times. These
are dataset-specific results, not a guarantee for user photos.

These are dataset test-set results, not a guarantee of real-world accuracy.
The freshness classes remain only Healthy and Rotten, and model confidence is
not calibrated. No minimum release accuracy has yet been agreed.

## Development checkpoint

| Project step | Status |
|---|---|
| 1. Project setup | Complete |
| 2. Dataset collection | Complete |
| 3. Data preprocessing | Complete; manifests and splits verified |
| 4. Model training | Complete; added a separate recognition candidate with matching freshness-domain images |
| 5. Model evaluation | Complete for saved models, including held-out rotten-banana checks |
| 6. Model saving | Complete; models, evaluation reports, and manifest/checksums |
| 7. Streamlit frontend | Complete: Home, Scanner, Results, Dashboard, History, About |
| 8. Model integration | Complete: local recognition and freshness inference |
| 9. Database integration | Complete: local SQLite result history and deletion |
| 10. Full testing and deployment | Testing in progress; deployment not started |
