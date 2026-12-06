# Surface Crack Detection using CNN

A Convolutional Neural Network that classifies industrial surface images as **Crack** or **No Crack** for automated defect detection, plus a prediction CLI, a Streamlit app and a test suite.

## What the script does
1. Validates the dataset folders (`Positive` = crack, `Negative` = no crack)
2. Builds a train / validation / test folder structure with a fixed random seed
3. Uses `ImageDataGenerator` for preprocessing and augmentation (128×128 images)
4. Trains a CNN (Conv2D, MaxPooling, BatchNormalization, Dropout) with EarlyStopping, ModelCheckpoint and ReduceLROnPlateau
5. Evaluates with a confusion matrix and classification report, and plots training curves and predictions

## Project layout
```
crack_detection_cnn.py    training entry point - run this to train
predict.py                prediction module + CLI
predict_app.py            Streamlit app: upload an image, get a verdict
crackdet/                 shared code (config, split, labels, baseline, model loading)
tests/                    pytest suite - runs with no dataset and no TensorFlow
```
`crackdet/` holds the logic the app and the tests need. **TensorFlow is imported only inside the functions that need it**, so everything except training works without it.

## Dataset
The dataset is **not included** in this repository because of its size.
Use the public *Surface Crack Detection* dataset (Positive / Negative concrete images, e.g. from Kaggle) and place it as:
```
CrackDataset/
├── Positive/
└── Negative/
```

## Run
Train the model (needs TensorFlow):
```bash
pip install -r requirements.txt
python crack_detection_cnn.py
```
It writes `Best_Crack_Detection_Model.keras` (best validation accuracy) and a final `.keras` model next to the script.

## Predict
Prediction does **not** need TensorFlow unless a trained model is present:
```bash
pip install -r requirements-app.txt
```

Command line:
```bash
python predict.py sample.jpg                  # one image
python predict.py a.jpg b.png --json          # several, as JSON
python predict.py sample.jpg --model Best_Crack_Detection_Model.keras
python predict.py sample.jpg --baseline       # force the placeholder
python predict.py sample.jpg --threshold 0.7  # stricter decision
```

Streamlit app — upload an image, get Crack / No Crack with a confidence score:
```bash
streamlit run predict_app.py
```

Both pick their predictor the same way:

| Situation | Predictor used |
|---|---|
| A `.keras` / `.h5` file is found **and** TensorFlow is installed | the trained CNN |
| Either is missing | a **classical placeholder baseline** |

The newest `.keras` / `.h5` file beside the script (or in `models/`) is used; `CRACK_MODEL_PATH=/path/to/model.keras` overrides that.

### The placeholder baseline
So that the app is usable before the first training run, `crackdet/baseline.py` falls back to a classical heuristic: it subtracts a local mean from a grayscale copy of the image and measures the fraction of unusually dark pixels, the edge density, and the depth of the dark tail, each relative to the image's own noise level. **It is not the CNN and nothing was trained to produce it** — the thresholds are hand-set. The UI, the CLI and the JSON output all mark these results as a placeholder (`is_placeholder: true`), and anything with dark thin lines in it — text, shadows, cables, tile joints — will read as a crack. Train the model for a real prediction.

### Importable API
```python
from predict import predict_image

result = predict_image("sample.jpg")
result.label              # 'Crack Detected' or 'No Crack'
result.crack_probability  # 0.0 - 1.0
result.confidence         # confidence in the class actually reported
result.is_placeholder     # True when the classical baseline produced it
```

## Test
```bash
pip install -r requirements-app.txt
pytest
```
234 tests, about a second, **no dataset and no TensorFlow required** — every image the suite needs is generated with numpy and PIL in `tests/synthetic.py`.

## What's verified
Run `pytest` and these are checked:

- **Split ratios** — 70 / 15 / 15 on both small and realistic file counts, every file in exactly one split, no overlap, rounding leftovers going to test.
- **Determinism** — the same seed gives the same split, different seeds differ, and re-running the preparation reproduces it file for file. One test pins *why* `get_image_files` sorts: with the same seed but a differently-ordered input list the split changes, so `os.listdir` order alone would make the seed meaningless across machines.
- **File-type filtering** — the five accepted extensions, case-insensitively; `.txt`, `.csv`, `.DS_Store`, extensionless files and subdirectories named like images are all skipped.
- **Class-index → label mapping** — the folder names are sorted alphabetically, so `Crack` is class **0** and a sigmoid output near 1.0 means *No Crack*. Tests cover both that mapping and the flipped one you get from `Positive` / `Negative`, so the decision logic can never be hard-coded to the wrong class.
- **Path safety** — a file name that resolves outside its destination folder (`../`, an absolute path, a symlink pointing out) is refused.
- **The classical baseline** — on generated cracked vs clean tiles it separates them with a wide margin, and stays below the threshold on grainy, smooth, dark, bright, flat and gradient surfaces with no crack.
- **Prediction plumbing** — predictor selection, model discovery (newest wins, `.h5` too, environment override), a corrupt model file falling back to the baseline instead of crashing, the CNN decision path exercised with a stand-in model, and the CLI's exit codes and JSON output.
- **The training script itself** — it still compiles, still calls `fit` / `evaluate` / `save`, still builds the same six split folders, and its constants still match `crackdet/config.py`, so the two cannot drift apart.

The Streamlit app was also driven end to end in a headless browser: uploading a generated cracked tile gives *Crack Detected*, a clean tile gives *No Crack*, and the page reports no JavaScript errors.

**Not verified:** the TensorFlow training path has never been executed here — there is no dataset in the repository and TensorFlow is not a test dependency. Training, the CNN's accuracy, and loading a real `.keras` file are all untested by this suite; the CNN prediction path is covered only with a stand-in model that returns a fixed sigmoid output.

## Tech stack
Python · TensorFlow / Keras · NumPy · scikit-learn · Matplotlib · Streamlit · Pillow · pytest

## Author

**Aditya Namdeo Parit** · B.Tech CSE (Hons. AI & ML), KIT's College of Engineering, Kolhapur  
GitHub: [Adityaparit02](https://github.com/Adityaparit02) · LinkedIn: [aditya-parit-3702a4232](https://www.linkedin.com/in/aditya-parit-3702a4232)
