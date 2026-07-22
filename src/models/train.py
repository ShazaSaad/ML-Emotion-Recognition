from src.data.load_data import load_datasets
from src.models.mobilenet import build_model, unfreeze_for_fine_tuning
from src.config import TRAIN_DIR, MODEL_PATH
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
import numpy as np


def _compute_class_weights(train_ds):
    labels = []
    for _, y in train_ds:
        labels.extend(y.numpy())

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(labels),
        y=labels
    )

    return dict(enumerate(weights))


def train():
    # NOTE: val_ds here is carved out of TRAIN_DIR (see load_data.py), not
    # TEST_DIR. TEST_DIR is a held-out set only ever touched in evaluate.py,
    # so the reported test metrics reflect data the model/callbacks never
    # saw or tuned against.
    train_ds, val_ds = load_datasets(TRAIN_DIR)

    # Computing class weights requires iterating the full training set once;
    # do that before caching/prefetch confuses iteration order.
    class_weights = _compute_class_weights(train_ds)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2
        ),
    ]

    model = build_model()

    print("Phase 1: training classifier head with frozen MobileNetV2 backbone")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        class_weight=class_weights,
        callbacks=callbacks
    )

    print("Phase 2: fine-tuning top backbone layers at a lower learning rate")
    model = unfreeze_for_fine_tuning(model)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # ModelCheckpoint already saved the best-val-accuracy epoch to MODEL_PATH,
    # but save again in case fine-tuning never beat the phase-1 best.
    model.save(MODEL_PATH)

    return history


if __name__ == "__main__":
    train()
