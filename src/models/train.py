from data.load_data import load_datasets
from models.mobilenet import build_model
from src.config import TRAIN_DIR, VAL_DIR, MODEL_PATH
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


def train():

    train_ds, val_ds = load_datasets(TRAIN_DIR, VAL_DIR)

    model = build_model()
    labels = []

    for _, y in train_ds:
        labels.extend(y.numpy())


    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(labels),
        y=labels
    )


    class_weights = dict(
        enumerate(class_weights)
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        class_weight=class_weights
    )

    model.save(MODEL_PATH)

    return history


if __name__ == "__main__":
    train()