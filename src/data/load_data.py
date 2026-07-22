# Load datasets from directories using TensorFlow's image_dataset_from_directory function
import tensorflow as tf
from src.config import IMG_SIZE, BATCH_SIZE

def load_datasets(train_dir, val_dir):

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

    return train_ds, val_ds