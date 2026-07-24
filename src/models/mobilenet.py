# model definition for MobileNetV2 architecture for emotion recognition
import tensorflow as tf
from src.config import IMG_SIZE, NUM_CLASSES, FINE_TUNE_FREEZE_UNTIL


def build_model():
    """
    Phase 1 model: MobileNetV2 backbone frozen, only the classifier
    head trains.
    Use this first so the randomly-initialized head doesn't send huge gradients
    back into the pretrained backbone.
    """

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)

    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def unfreeze_for_fine_tuning(model,
                             freeze_until=FINE_TUNE_FREEZE_UNTIL,
                             learning_rate=1e-5):
    """
    Phase 2: unfreeze the top layers of the MobileNetV2 backbone (everything
    after `freeze_until`) and recompile with a much smaller learning rate.
    This is the step that actually recovers most of the accuracy gain over
    the frozen-backbone baseline (~50% -> ~58% val accuracy on FER2013 in
    experimentation) but was previously missing from this script, so training
    with it alone left the model well below what the notebook achieved.
    """

    base_model = model.layers[0]
    base_model.trainable = True

    for layer in base_model._layers[:freeze_until]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
