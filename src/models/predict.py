import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from src.config import MODEL_PATH, CLASS_NAMES


class EmotionPredictor:

    def __init__(self):
        self.model = load_model(MODEL_PATH)

    def predict_batch(self, faces):
        preds = self.model.predict(faces, verbose=0)

        results = []
        for p in preds:
            label = CLASS_NAMES[np.argmax(p)]
            confidence = np.max(p)
            results.append((label, confidence))

        return results