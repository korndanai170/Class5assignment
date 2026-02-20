"""Training script for class2 model."""

from tensorflow import keras
from src.utils import load_and_preprocess_data
from src.models import build_class2_model
import os

# Create output directory
os.makedirs('example/class2', exist_ok=True)

# Load and preprocess data
X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder, feature_names = load_and_preprocess_data(
    data_path='data/bank-full.csv',
    test_size=0.2,
    random_state=42,
    stratify=True
)

# Build model
print("\nBuilding neural network model...")
model = build_class2_model(X_train_scaled.shape[1])

# Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)

# Display model summary
model.summary()

# Train the model
print("\nTraining the model...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
    ]
)

# Evaluate the model on test set
print("\nEvaluating the model...")
test_loss, test_accuracy, test_auc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test AUC: {test_auc:.4f}")

# Make predictions
y_pred_proba = model.predict(X_test_scaled, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

# Display classification report
from sklearn.metrics import classification_report, confusion_matrix
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the model
model.save('example/class2/bank_classification_model.h5')
print("\nModel saved to example/class2/bank_classification_model.h5")
