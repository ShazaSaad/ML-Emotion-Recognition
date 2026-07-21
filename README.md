# ML-Emotion-Recognition
Detect emotions live from your webcam using AI. A full-stack ML project combining computer vision, deep learning, and real-time inference.

# Folder Structure

```
emotion-recognition/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── eda.ipynb
│   └── experiments.ipynb
│
├── src/
│   ├── __init__.py
│
│   ├── data/
│   │   ├── load_data.py
│   │   ├── preprocess.py
│   │   └── augment.py
│
│   ├── models/
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│
│   ├── utils/
│   │   ├── config.py
│   │   ├── metrics.py
│   │   └── visualization.py
│
│   └── inference/
│       ├── webcam.py
│       └── face_detection.py
│
├── models/
│   ├── checkpoints/
│   └── final_model.h5
│
├── app/   ← (optional for later)
│   ├── backend/
│   │   └── main.py
│   └── frontend/
│       └── (react app later)
│
├── tests/
│   └── test_preprocessing.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── config.yaml
```
