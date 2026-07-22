# 🎭 Real-Time Facial Emotion Recognition Using Deep Learning

A deep learning-based facial emotion recognition system capable of classifying human facial expressions into seven emotion categories and performing real-time prediction through a webcam.

The project uses **transfer learning with MobileNetV2**, combined with **OpenCV-based face detection**, to create an end-to-end emotion recognition pipeline.

---

# 📌 Project Overview

Facial expressions provide important information about human emotions. This project explores the ability of deep learning models to automatically classify facial expressions and deploy the trained model for real-time webcam inference.

The system can recognize:

- 😠 Angry
- 🤢 Disgust
- 😨 Fear
- 😊 Happy
- 😐 Neutral
- 😢 Sad
- 😲 Surprise

The final pipeline:

```
Webcam
   ↓
Face Detection
   ↓
Face Cropping
   ↓
Image Preprocessing
   ↓
MobileNetV2 Emotion Classifier
   ↓
Emotion + Confidence Score
```

---

# 🚀 Features

## Machine Learning Pipeline

✅ Dataset exploration and analysis  
✅ Image preprocessing pipeline  
✅ CNN baseline experimentation  
✅ Data augmentation experiments  
✅ MobileNetV2 transfer learning  
✅ Model evaluation with classification metrics  


## Real-Time Application

✅ Webcam integration  
✅ Face detection using OpenCV Haar Cascade  
✅ Multi-face emotion prediction  
✅ Confidence score display  
✅ Real-time bounding boxes  


---

# 🏗️ Project Structure

```
emotion-recognition/

│
├── data/
│   └── raw/
│       ├── train/
│       └── test/
│
├── notebooks/
│   ├── eda.ipynb
│   └── experiments.ipynb
│
├── models/
│   └── mobilenetv2_emotion_model.keras
│
├── src/
│   │
│   ├── data/
│   │   ├── load_data.py
│   │   ├── preprocess.py
│   │   └── augment.py
│   │
│   ├── models/
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   ├── utils/
│   │   ├── config.py
│   │   ├── metrics.py
│   │   └── visualization.py
│   │
│   └── inference/
│       ├── webcam.py
│       └── face_detection.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🛠️ Installation & Setup

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/emotion-recognition.git

cd emotion-recognition
```

---

## 2. Create Virtual Environment

Recommended:

```bash
python -m venv venv
```

Activate environment:

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Requirements

Main libraries:

```
tensorflow
opencv-python
numpy
pandas
scikit-learn
matplotlib
seaborn
```

Install manually if needed:

```bash
pip install tensorflow opencv-python numpy pandas scikit-learn matplotlib seaborn
```

---

# 📂 Dataset Setup

The project expects the dataset to follow this structure:

```
data/
└── raw/
    |
    ├── train/
    │   ├── Angry/
    │   ├── Disgust/
    │   ├── Fear/
    │   ├── Happy/
    │   ├── Neutral/
    │   ├── Sad/
    │   └── Surprise/
    │
    └── test/
        ├── Angry/
        ├── Disgust/
        ├── Fear/
        ├── Happy/
        ├── Neutral/
        ├── Sad/
        └── Surprise/
```

Each folder should contain the corresponding emotion images.

---

# 🧪 Exploratory Data Analysis

To explore the dataset:

```
notebooks/eda.ipynb
```

The analysis includes:

- Class distribution
- Sample images
- Image dimensions
- Dataset quality checks
- Preprocessing decisions

---

# 🔬 Model Experiments

All experiments are located in:

```
notebooks/experiments.ipynb
```

Experiments performed:

## Experiment 1 — Baseline CNN

Purpose:

Establish a performance benchmark.

---

## Experiment 2 — CNN + Data Augmentation

Purpose:

Improve generalization.

Result:

Augmentation reduced validation performance, suggesting some transformations introduced unrealistic facial variations.

---

## Experiment 3 — MobileNetV2 Transfer Learning

Purpose:

Improve feature extraction and real-world performance.

The final model uses:

- MobileNetV2 backbone
- ImageNet pretrained weights
- Custom emotion classification head

---

# 🏋️ Training the Model

Train the model using:

```bash
python -m src.models.train
```

The training pipeline:

1. Loads dataset
2. Applies preprocessing
3. Builds MobileNetV2 model
4. Trains classifier
5. Saves trained model

The trained model will be saved to:

```
models/mobilenetv2_emotion_model.keras
```

---

# 📊 Evaluating the Model

Run:

```bash
python -m src.models.evaluate
```

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report

Example:

```
              precision    recall    f1-score

Angry            0.72       0.68       0.70
Happy            0.84       0.88       0.86
Sad              0.70       0.65       0.67

```

---

# 🎥 Running Real-Time Webcam Detection

Start webcam emotion recognition:

```bash
python -m src.inference.webcam
```

The application will:

1. Open your webcam
2. Detect faces
3. Crop detected faces
4. Predict emotion
5. Display label and confidence

Example:

```
Happy (0.92)
```

Press:

```
ESC
```

to exit.

---

# 🧠 Model Architecture

Final model:

```
Input Image
(96x96 RGB)

        ↓

MobileNetV2
(Feature Extraction)

        ↓

Global Average Pooling

        ↓

Dense Layer
(128 neurons)

        ↓

Dropout

        ↓

Softmax Output

        ↓

7 Emotion Classes
```

---

# 📈 Future Improvements

Possible improvements:

## Better Face Detection

Replace Haar Cascade with:

- MediaPipe Face Detection
- MTCNN
- OpenCV DNN Face Detector


## Model Improvements

- Fine-tune MobileNetV2 layers
- Experiment with EfficientNet
- Use class weighting
- Add more diverse training data


## Application Improvements

- Build a Streamlit interface
- Deploy as a web application
- Add emotion tracking over time
- Add prediction smoothing

---

# 📝 Lessons Learned

Key findings from experimentation:

- Facial emotion datasets contain significant class similarity
- Data augmentation must be carefully selected for facial data
- Transfer learning improves generalization
- Real-time deployment requires optimizing both accuracy and speed

---

# 👩‍💻 Author

**Shaza Saad**

Data Science & Artificial Intelligence Student

---

# ⭐ Acknowledgements

- TensorFlow / Keras
- OpenCV
- MobileNetV2 architecture
- Facial emotion recognition datasets