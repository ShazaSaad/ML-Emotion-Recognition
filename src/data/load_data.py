# Load datasets from directories using TensorFlow's
# image_dataset_from_directory function
import tensorflow as tf
from src.config import IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT

# MobileNetV2 was pretrained with inputs scaled to [-1, 1] via this function.
# preprocess_face() (src/data/preprocess.py) already applies it for webcam
# inference, so the training pipeline has to apply it too or the model sees
# a completely different input distribution at train vs. inference time.
_preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input


def load_datasets(train_dir, val_dir=None):
    """
    Loads a training set and a validation set.

    If val_dir is None (or equal to train_dir), the validation set is carved
    out of train_dir using VALIDATION_SPLIT, so the held-out test set never
    gets used for training decisions (early stopping, checkpoint selection,
    hyperparameter tuning). Pass the real test directory separately, only in
    evaluate.py, for the final reported metrics.
    """

    if val_dir is None or val_dir == train_dir:
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            train_dir,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            color_mode="rgb",
            shuffle=True,
            validation_split=VALIDATION_SPLIT,
            subset="training",
            seed=42
        )

        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            train_dir,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            color_mode="rgb",
            shuffle=False,
            validation_split=VALIDATION_SPLIT,
            subset="validation",
            seed=42
        )
    else:
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            train_dir,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            color_mode="rgb",
            shuffle=True
        )

        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            val_dir,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            color_mode="rgb",
            shuffle=False
        )

    train_ds = train_ds.map(lambda x, y: (_preprocess_input(x), y))
    val_ds = val_ds.map(lambda x, y: (_preprocess_input(x), y))

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds
