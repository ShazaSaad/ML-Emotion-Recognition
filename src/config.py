# Configuration file for the emotion recognition project
IMG_SIZE = 96
BATCH_SIZE = 32

TRAIN_DIR = "data/raw/train"
TEST_DIR = "data/raw/test"

# NOTE: FER2013 only ships train/ and test/ folders, no separate validation split.
# VAL_DIR is carved out of TRAIN_DIR at load time (see load_data.py) using
# VALIDATION_SPLIT below, so that TEST_DIR stays a true untouched holdout set
# used only in evaluate.py, and never influences training/checkpoint decisions.
VAL_DIR = TRAIN_DIR
VALIDATION_SPLIT = 0.15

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

NUM_CLASSES = len(CLASS_NAMES)

# Number of MobileNetV2 layers (counting from the input) to keep frozen
# during the fine-tuning phase. Everything after this index is unfrozen.
FINE_TUNE_FREEZE_UNTIL = 100