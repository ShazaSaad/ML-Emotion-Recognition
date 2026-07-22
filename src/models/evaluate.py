import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model

from data.load_data import load_datasets
from src.config import VAL_DIR, MODEL_PATH, CLASS_NAMES


def evaluate():

    _, val_ds = load_datasets(VAL_DIR, VAL_DIR)

    model = load_model(MODEL_PATH)

    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)

        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))


if __name__ == "__main__":
    evaluate()