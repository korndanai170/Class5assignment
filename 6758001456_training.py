"""
Training script for pizza vs not_pizza classification.
File format follows exam requirement: studentid_training.py
"""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configuration
path_data = "/Users/korndanai/Downloads/pizza_not_pizza"
model_dir = "examples"
model_name = "6758001456_model.h5"
img_height = 128
img_width = 128
batch_size = 32
epochs = 15
seed = 42

os.makedirs(model_dir, exist_ok=True)

# Load train/validation datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    path_data,
    validation_split=0.2,
    subset="training",
    seed=seed,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode="binary",
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    path_data,
    validation_split=0.2,
    subset="validation",
    seed=seed,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode="binary",
)

class_names = train_ds.class_names
print(f"Classes: {class_names}")

# Performance optimization
autotune = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=autotune)
val_ds = val_ds.prefetch(buffer_size=autotune)

# Simple CNN architecture (neural network design)
model = keras.Sequential(
    [
        layers.Rescaling(1.0 / 255, input_shape=(img_height, img_width, 3)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ]
)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=callbacks,
)

save_path = os.path.join(model_dir, model_name)
model.save(save_path)
print(f"Model saved to: {save_path}")
