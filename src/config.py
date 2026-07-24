# Configuration file for the emotion recognition project
IMG_SIZE = 96
BATCH_SIZE = 32

# FER+ (see scripts/build_ferplus_dataset.py) provides a real 3-way split via
# the original Usage column (Training / PublicTest / PrivateTest), so we no
# longer need to carve a validation set out of TRAIN_DIR like the plain
# FER2013 setup did. PublicTest -> val (used for early stopping/checkpoints),
# PrivateTest -> test (touched only in evaluate.py, for final reported metrics)
DATA_ROOT = "data/raw_ferplus"
TRAIN_DIR = f"{DATA_ROOT}/train"
VAL_DIR = f"{DATA_ROOT}/val"
TEST_DIR = f"{DATA_ROOT}/test"

MODEL_PATH = "models/mobilenetv2_emotion_model.keras"

# Fallback only: used by load_data.py if VAL_DIR ever points back at
# TRAIN_DIR (e.g. reverting to plain FER2013, which has no real val split).
VALIDATION_SPLIT = 0.15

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
