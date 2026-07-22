import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model
import tensorflow as tf

from src.config import TEST_DIR, MODEL_PATH, CLASS_NAMES, IMG_SIZE, BATCH_SIZE

_preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input


def evaluate():
    # This must be the untouched test set, not the validation split used
    # during training, or the reported metrics are optimistic.
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode="rgb",
        shuffle=False
    )
    test_ds = test_ds.map(lambda x, y: (_preprocess_input(x), y))

    model = load_model(MODEL_PATH)

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)

        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))


if __name__ == "__main__":
    evaluate()
