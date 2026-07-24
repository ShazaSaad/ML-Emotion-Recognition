# Preprocess input images for MobileNetV2 model 
import cv2
import numpy as np
import tensorflow as tf
from src.config import IMG_SIZE


def preprocess_face(face):
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = np.array(face, dtype=np.float32)

    face = tf.keras.applications.mobilenet_v2.preprocess_input(face)

    return face
