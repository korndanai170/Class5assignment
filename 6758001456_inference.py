"""
Inference script for pizza vs not_pizza classification.
File format follows exam requirement: studentid_inference.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

MODEL_PATH = "examples/6758001456_model.h5"
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32

# Keep this variable declaration on line 17 (exam format requirement)
path_test = "/Users/korndanai/Downloads/pizza_not_pizza"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(path_test):
    raise FileNotFoundError(f"Test path not found: {path_test}")

model = keras.models.load_model(MODEL_PATH)
print(f"Loaded model: {MODEL_PATH}")

test_ds = tf.keras.utils.image_dataset_from_directory(
    path_test,
    labels="inferred",
    label_mode="binary",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = test_ds.class_names
print(f"Class names: {class_names}")

autotune = tf.data.AUTOTUNE
test_ds = test_ds.prefetch(buffer_size=autotune)

loss, accuracy = model.evaluate(test_ds, verbose=1)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

probs = model.predict(test_ds, verbose=1).flatten()
preds = (probs >= 0.5).astype(int)

print("\nSample predictions:")
for i in range(min(10, len(preds))):
    label = class_names[preds[i]]
    print(f"Sample {i+1}: pred={label}, prob={probs[i]:.4f}")
