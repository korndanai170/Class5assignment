"""
Transfer-learning training + evaluation for Class5 (cats vs dogs)
Uses MobileNetV2 pretrained on ImageNet with a custom head suitable for 128x128 input.
Saves model and evaluation artifacts under examples/
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from datetime import datetime

# Config
DATA_DIR = 'data/archive/train'
TEST_DIR = 'data/archive/test'
MODEL_SAVE_DIR = 'examples'
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


def create_model(input_shape=(128,128,3), num_classes=2):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    # small extra block to increase separability
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs)
    return model


def plot_confusion(cm, classes, out_path):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )

    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    val_gen = val_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    print(f"Train samples: {train_gen.samples}, Val samples: {val_gen.samples}, Test samples: {test_gen.samples}")

    model = create_model(input_shape=(IMG_HEIGHT,IMG_WIDTH,3), num_classes=train_gen.num_classes)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = os.path.join(MODEL_SAVE_DIR, f'cats_dogs_model_transfer_class5_{timestamp}.h5')

    callbacks = [
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1)
    ]

    history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=callbacks, verbose=1)

    final_model_path = os.path.join(MODEL_SAVE_DIR, f'cats_dogs_model_transfer_class5_final.h5')
    model.save(final_model_path)
    print(f"Saved final model to {final_model_path}")

    # Evaluate on test set
    loss, acc = model.evaluate(test_gen, verbose=1)
    print(f"Test Loss: {loss:.4f}, Test Acc: {acc:.4f}")

    # Predictions and metrics
    test_gen.reset()
    preds = model.predict(test_gen, verbose=1)
    pred_classes = np.argmax(preds, axis=1)
    true_classes = test_gen.classes
    class_names = list(test_gen.class_indices.keys())

    cm = confusion_matrix(true_classes, pred_classes)
    plot_confusion(cm, class_names, os.path.join(MODEL_SAVE_DIR, 'confusion_matrix_class5_transfer.png'))

    report = classification_report(true_classes, pred_classes, target_names=class_names, digits=4)
    f1 = None
    # Extract F1 for class 'dogs' avg or macro - compute macro f1
    # use sklearn metrics for f1_score could be imported, but derive from classification_report text
    try:
        from sklearn.metrics import f1_score
        f1_macro = f1_score(true_classes, pred_classes, average='macro')
    except Exception:
        f1_macro = None

    metrics_path = os.path.join(MODEL_SAVE_DIR, 'evaluation_metrics_class5_transfer.txt')
    with open(metrics_path, 'w') as f:
        f.write('Model: ' + final_model_path + '\n')
        f.write(f'Test Loss: {loss:.4f}\n')
        f.write(f'Test Accuracy: {acc:.4f}\n')
        f.write('\nClassification Report:\n')
        f.write(report + '\n')
        if f1_macro is not None:
            f.write(f'Macro F1: {f1_macro:.4f}\n')

    print(f"Saved evaluation to {metrics_path}")

    return model, history


if __name__ == '__main__':
    main()
