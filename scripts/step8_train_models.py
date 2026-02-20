"""
Step 8: Train 1-2 models (Logistic Regression baseline, Random Forest)
Save: Accuracy, Recall, Confusion matrix, models

Usage:
  python scripts/step8_train_models.py
"""

import json
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PREPARED_DIR = os.path.join(PROJECT_ROOT, "data", "bank_prepared")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "step8")
RANDOM_STATE = 42
CLASS_NAMES = ["no", "yes"]


def load_data():
    """Load prepared train/test data."""
    X_train = np.load(os.path.join(PREPARED_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(PREPARED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PREPARED_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(PREPARED_DIR, "y_test.npy"))
    return X_train, X_test, y_train, y_test


def plot_confusion_matrix(cm, model_name, output_dir):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {model_name}")
    path = os.path.join(output_dir, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.jpg")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def evaluate_model(model, X_test, y_test, model_name, output_dir):
    """Compute metrics and save results."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    recall_pos = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall_neg = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    results = {
        "model": model_name,
        "accuracy": float(accuracy),
        "recall_positive": float(recall_pos),
        "recall_negative": float(recall_neg),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }

    plot_confusion_matrix(cm, model_name, output_dir)

    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Step 8: Train models (Logistic Regression, Random Forest)")
    print("Loading prepared data...")
    X_train, X_test, y_train, y_test = load_data()
    print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}, Features: {X_train.shape[1]}")

    all_results = {}

    # 1. Logistic Regression (baseline)
    print("\n--- Logistic Regression (baseline) ---")
    lr = LogisticRegression(
        random_state=RANDOM_STATE, max_iter=2000, solver="lbfgs",
        C=0.5, class_weight="balanced"
    )
    lr.fit(X_train, y_train)
    lr_results = evaluate_model(lr, X_test, y_test, "Logistic Regression", OUTPUT_DIR)
    all_results["logistic_regression"] = lr_results
    joblib.dump(lr, os.path.join(OUTPUT_DIR, "logistic_regression.joblib"))

    print(f"  Accuracy: {lr_results['accuracy']:.4f}")
    print(f"  Recall (yes): {lr_results['recall_positive']:.4f}")
    print(f"  Confusion matrix:\n{np.array(lr_results['confusion_matrix'])}")

    # 2. Random Forest (strong)
    print("\n--- Random Forest ---")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_results = evaluate_model(rf, X_test, y_test, "Random Forest", OUTPUT_DIR)
    all_results["random_forest"] = rf_results
    joblib.dump(rf, os.path.join(OUTPUT_DIR, "random_forest.joblib"))

    print(f"  Accuracy: {rf_results['accuracy']:.4f}")
    print(f"  Recall (yes): {rf_results['recall_positive']:.4f}")
    print(f"  Confusion matrix:\n{np.array(rf_results['confusion_matrix'])}")

    # Save JSON (convert numpy types for serialization)
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj

    metrics_path = os.path.join(OUTPUT_DIR, "step8_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(convert(all_results), f, indent=2)

    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"{'Model':<25} {'Accuracy':>10} {'Recall(yes)':>12}")
    print("-" * 50)
    print(f"{'Logistic Regression':<25} {lr_results['accuracy']:>10.4f} {lr_results['recall_positive']:>12.4f}")
    print(f"{'Random Forest':<25} {rf_results['accuracy']:>10.4f} {rf_results['recall_positive']:>12.4f}")
    print("=" * 50)
    print(f"\nSaved to {OUTPUT_DIR}/")
    print("  logistic_regression.joblib, random_forest.joblib")
    print("  confusion_matrix_logistic_regression.jpg, confusion_matrix_random_forest.jpg")
    print("  step8_metrics.json")


if __name__ == "__main__":
    main()
