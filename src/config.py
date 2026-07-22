# Configuration file for the emotion recognition project
IMG_SIZE = 96
BATCH_SIZE = 32

TRAIN_DIR = "../data/raw/train"
TEST_DIR = "../data/raw/test"

MODEL_PATH = "models/mobilenetv2_emotion_model.keras"

CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]