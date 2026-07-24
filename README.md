# 🎭 Real-Time Facial Emotion Recognition Using Deep Learning

A deep learning system that classifies facial expressions into seven emotion categories and runs live inference from a webcam feed, built with **transfer learning (MobileNetV2)** and **OpenCV face detection**.

---

## 📌 Overview

Facial expressions carry a lot of information about human emotion, and this project explores how well a lightweight, transfer-learned CNN can classify them in real time on commodity hardware — using the classic **FER2013** dataset (35,887 grayscale-derived facial crops across 7 classes), relabeled with **[FER+](https://github.com/microsoft/FERPlus)** crowd-sourced annotations (10 human votes per image) to reduce the label noise in the original single-annotator labels.

Recognized emotions:

😠 Angry · 🤢 Disgust · 😨 Fear · 😊 Happy · 😐 Neutral · 😢 Sad · 😲 Surprise

Pipeline:

```
Webcam → Face Detection (Haar Cascade) → Face Crop → Preprocessing → MobileNetV2 Classifier → Emotion + Confidence
```

---

## 📊 Results

### Pre-FER+ baseline (original single-annotator FER2013 labels)

Three architectures were benchmarked on the FER2013 test set (7,178 images) before landing on the final model — a MobileNetV2 backbone fine-tuned in two phases (frozen head training, then partial backbone unfreezing at a low learning rate) with class-weighted loss to counter the dataset's imbalance (e.g. 7,215 "Happy" training images vs. 436 "Disgust").

| Experiment                                  | Test Accuracy | Weighted F1 |
|----------------------------------------------|:---:|:---:|
| Baseline CNN (grayscale, from scratch)       | 53% | 0.53 |
| CNN + Data Augmentation                      | 13% (diverged) | 0.03 |
| MobileNetV2, frozen backbone                 | 50% | 0.49 |
| **MobileNetV2, fine-tuned**                  | **58%** | **0.57** |

Per-class performance:

| Class     | Precision | Recall | F1-score | Support |
|-----------|:---:|:---:|:---:|:---:|
| Angry     | 0.44 | 0.52 | 0.48 | 958 |
| Disgust   | 0.54 | 0.66 | 0.59 | 111 |
| Fear      | 0.49 | 0.38 | 0.43 | 1024 |
| Happy     | 0.76 | 0.76 | 0.76 | 1774 |
| Neutral   | 0.50 | 0.52 | 0.51 | 1233 |
| Sad       | 0.48 | 0.46 | 0.47 | 1247 |
| Surprise  | 0.70 | 0.75 | 0.72 | 831 |

**Training curves (fine-tuning phase):**

<p align="center">
  <img src="assets/accuracy_curve.png" width="420"/>
  <img src="assets/loss_curve.png" width="420"/>
</p>

**Confusion matrix (fine-tuned model, test set):**

<p align="center">
  <img src="assets/confusion_matrix.png" width="480"/>
</p>

Happy and Surprise are the most reliably recognized (distinctive facial geometry), while Fear and Sad are most often confused with each other and with Neutral — consistent with published FER2013 baselines, where inter-annotator agreement on these classes is itself limited. 58% is in line with lightweight single-model results reported on this dataset; the published leaderboard's ~75%+ entries generally rely on deeper ensembles and heavier augmentation.

### FER+ relabeled dataset (current)

The pipeline now trains on [FER+](https://github.com/microsoft/FERPlus)-relabeled data (`scripts/build_ferplus_dataset.py`), which replaces FER2013's single, often-noisy label per image with the majority vote across 10 human annotators, and uses FER+'s real `PublicTest`/`PrivateTest` split for validation/test instead of a validation set carved out of the training data.

> _Results and updated confusion matrix/curves to be added here after retraining on the FER+ labels — swap in the new numbers from `python -m src.models.evaluate` once training finishes._

---

## 🔧 What Was Fixed / Improved

The version in this repo went through a debugging pass that closed a gap between the code in `src/` and the notebook experiments that had actually produced the shipped model. Notable fixes:

- **Train/inference preprocessing mismatch.** The webcam inference path applied MobileNetV2's `preprocess_input` (scaling pixels to `[-1, 1]`), but the training data pipeline never did — so the model was being trained on raw `[0, 255]` pixels and evaluated on a completely different input distribution. This alone is enough to badly cap accuracy. `load_data.py` now applies the same `preprocess_input` used at inference.
- **No fine-tuning phase.** `mobilenet.py` permanently froze the MobileNetV2 backbone, so training could only reach the frozen-backbone ceiling (~50%). The experimentation notebook's real accuracy gain (50% → 58%) came from a second phase that unfreezes the top backbone layers at a lower learning rate — that phase is now implemented as `unfreeze_for_fine_tuning()` and wired into `train.py`.
- **Test-set leakage risk.** `train.py`/`evaluate.py` referenced a `VAL_DIR` that didn't exist in `config.py`; the most likely fix devs reach for is pointing it at the test set, which quietly turns the "held-out" test metrics into numbers the model was indirectly tuned against. Validation data is now split out of `TRAIN_DIR` instead, so `TEST_DIR` is only ever touched once, in `evaluate.py`, for final reporting.
- **Broken imports / missing config values.** `train.py` and `evaluate.py` imported from `data.*` / `models.*` instead of `src.data.*` / `src.models.*`, and referenced `NUM_CLASSES` and `VAL_DIR`, neither of which existed in `config.py` — both scripts would fail before training even started.
- **No early stopping or checkpointing.** Training ran a fixed number of epochs and saved whatever the last epoch produced. `train.py` now uses `ModelCheckpoint` (best `val_accuracy`), `EarlyStopping`, and `ReduceLROnPlateau`.
- **Label noise.** FER2013's original labels are single-annotator and known to be noisy — a meaningful share of the Fear/Sad/Neutral confusion in the baseline model is plausibly mislabeled data, not a model capacity problem. `scripts/build_ferplus_dataset.py` rebuilds the dataset from [FER+](https://github.com/microsoft/FERPlus)'s crowd-sourced relabeling (10 votes/image, majority-vote label, ambiguous images with <5 agreeing votes dropped), and swaps the old carved-15%-from-train validation hack for FER+'s real `PublicTest` split.

## 🎥 Real-Time Webcam Improvements

- Each of the 7 emotion classes now renders in a **distinct bounding-box/label color**, so the predicted class is readable at a glance without reading the text label first (e.g. red for Angry, gold for Happy, blue for Sad).

---

## 🚀 Features

**ML Pipeline:** dataset exploration & class-balance analysis · MobileNetV2 transfer learning · two-phase fine-tuning · class-weighted loss · held-out test evaluation with full classification report + confusion matrix

**Real-Time Application:** webcam capture · Haar Cascade face detection · multi-face batched prediction · per-class color-coded bounding boxes · confidence score display

---

## 🏗️ Project Structure

```
ML-Emotion-Recognition/
├── assets/                          # result plots used in this README
├── data/
│   ├── ferplus_raw/                 # fer2013.csv + fer2013new.csv (source CSVs)
│   └── raw_ferplus/{train,val,test}/ # FER+-relabeled images, built by the script below
├── scripts/
│   └── build_ferplus_dataset.py     # rebuilds raw_ferplus/ from the source CSVs
├── notebooks/
│   ├── eda.ipynb                    # class distribution, sample images
│   └── experiments.ipynb            # baseline CNN → augmentation → MobileNetV2
├── models/
│   └── mobilenetv2_emotion_model.keras
├── src/
│   ├── config.py
│   ├── data/            (load_data.py, preprocess.py, augment.py)
│   ├── models/           (mobilenet.py, train.py, evaluate.py, predict.py)
│   ├── inference/        (webcam.py, face_detection.py)
│   └── utils/            (metrics.py, visualization.py)
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation & Setup

```bash
git clone https://github.com/shazasaad/ML-Emotion-Recognition.git
cd ML-Emotion-Recognition

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**Dataset layout expected under `data/raw/`:**

```
data/raw/
├── train/{angry,disgust,fear,happy,neutral,sad,surprise}/
└── test/{angry,disgust,fear,happy,neutral,sad,surprise}/
```

---

## 🏋️ Training

```bash
python -m src.models.train
```

Runs phase 1 (frozen backbone) then phase 2 (fine-tuning, unfrozen top layers), with class weighting, early stopping, and checkpointing to `models/mobilenetv2_emotion_model.keras`.

## 📊 Evaluating

```bash
python -m src.models.evaluate
```

Reports precision/recall/F1 per class on the untouched test set.

## 🎥 Running Webcam Inference

```bash
python -m src.inference.webcam
```

Press `ESC` to exit.

---

## 🧠 Model Architecture

```
Input (96×96 RGB) → MobileNetV2 (ImageNet-pretrained) → GlobalAveragePooling2D
                  → Dense(128, relu) → Dropout(0.5) → Dense(7, softmax)
```

---

## 📈 Future Improvements

- Replace Haar Cascade with MediaPipe / OpenCV DNN face detector for more robust detection under pose and lighting variation
- Try EfficientNet-B0 or a deeper fine-tuned backbone
- Address Fear/Sad/Neutral confusion with targeted augmentation or auxiliary landmark features
- Temporal smoothing of predictions across frames for a steadier webcam UX
- Streamlit or web deployment

---

## 📝 Lessons Learned

- Input preprocessing has to match exactly between training and inference — a silent mismatch here can look like "the model just isn't very accurate" when the real issue is a distribution shift you introduced yourself
- A held-out test set stops being a reliable signal the moment it's used anywhere in the training loop, even indirectly
- Freezing a pretrained backbone gets you a reasonable baseline fast, but a second fine-tuning pass at a low learning rate is usually where most of the remaining accuracy is
- Class imbalance (16:1 in this dataset) needs explicit handling — `class_weight="balanced"` was the difference between 1% and 66% recall on the minority "Disgust" class

---

## 👩‍💻 Author

**Shaza Saad** — Data Science & Artificial Intelligence, University of Doha for Science and Technology

---

## ⭐ Acknowledgements

TensorFlow / Keras · OpenCV · MobileNetV2 · FER2013 dataset