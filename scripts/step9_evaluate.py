"""
Step 9: Evaluate properly on test set.
Compute: Accuracy, Recall, Precision, F1-score, Confusion matrix plot.

Usage:
  python scripts/step9_evaluate.py
"""

import json
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PREPARED_DIR = os.path.join(PROJECT_ROOT, "data", "bank_prepared")
MODELS_DIR = os.path.join(PROJECT_ROOT, "output", "step8")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "step9")
CLASS_NAMES = ["no", "yes"]


def load_data():
    """Load test data."""
    X_test = np.load(os.path.join(PREPARED_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(PREPARED_DIR, "y_test.npy"))
    return X_test, y_test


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
    """Compute all metrics on test set."""
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average=None, zero_division=0)
    recall = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
    precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    precision_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred)

    results = {
        "model": model_name,
        "accuracy": float(accuracy),
        "precision": {c: float(p) for c, p in zip(CLASS_NAMES, precision)},
        "recall": {c: float(r) for c, r in zip(CLASS_NAMES, recall)},
        "f1_score": {c: float(f) for c, f in zip(CLASS_NAMES, f1)},
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }

    plot_confusion_matrix(cm, model_name, output_dir)
    return results


def save_evaluation_report(all_results, output_dir):
    """Save evaluation report as JSON and text."""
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

    with open(os.path.join(output_dir, "step9_evaluation.json"), "w") as f:
        json.dump(convert(all_results), f, indent=2)

    # Text report
    lines = ["Step 9: Evaluation on Test Set", "=" * 60]
    for model_key, r in all_results.items():
        lines.append(f"\n--- {r['model']} ---")
        lines.append(f"  Accuracy:  {r['accuracy']:.4f}")
        lines.append(f"  Precision: no={r['precision']['no']:.4f}, yes={r['precision']['yes']:.4f} (macro={r['precision_macro']:.4f})")
        lines.append(f"  Recall:    no={r['recall']['no']:.4f}, yes={r['recall']['yes']:.4f} (macro={r['recall_macro']:.4f})")
        lines.append(f"  F1-score:  no={r['f1_score']['no']:.4f}, yes={r['f1_score']['yes']:.4f} (macro={r['f1_macro']:.4f})")
        lines.append(f"  Confusion matrix:\n{np.array(r['confusion_matrix'])}")
        lines.append("")

    with open(os.path.join(output_dir, "evaluation_report.txt"), "w") as f:
        f.write("\n".join(lines))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Step 9: Evaluate models on test set")
    print("Loading test data...")
    X_test, y_test = load_data()
    print(f"  Test samples: {len(y_test)}, Features: {X_test.shape[1]}")

    all_results = {}
    model_files = [
        ("logistic_regression.joblib", "Logistic Regression"),
        ("random_forest.joblib", "Random Forest"),
    ]

    for model_file, model_name in model_files:
        path = os.path.join(MODELS_DIR, model_file)
        if not os.path.exists(path):
            print(f"  Skipping {model_name}: {path} not found")
            continue
        print(f"\n--- Evaluating {model_name} ---")
        model = joblib.load(path)
        results = evaluate_model(model, X_test, y_test, model_name, OUTPUT_DIR)
        all_results[model_file.replace(".joblib", "")] = results

        print(f"  Accuracy:  {results['accuracy']:.4f}")
        print(f"  Precision: {results['precision']}")
        print(f"  Recall:    {results['recall']}")
        print(f"  F1-score: {results['f1_score']}")
        print(f"  Confusion matrix:\n{np.array(results['confusion_matrix'])}")

    save_evaluation_report(all_results, OUTPUT_DIR)

    # Summary table
    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY (Test Set)")
    print("=" * 65)
    print(f"{'Model':<25} {'Accuracy':>9} {'Precision':>9} {'Recall':>9} {'F1-score':>9}")
    print("-" * 65)
    for key, r in all_results.items():
        name = r["model"][:24]
        print(f"{name:<25} {r['accuracy']:>9.4f} {r['precision_macro']:>9.4f} {r['recall_macro']:>9.4f} {r['f1_macro']:>9.4f}")
    print("=" * 65)
    print(f"\nSaved to {OUTPUT_DIR}/")
    print("  step9_evaluation.json, evaluation_report.txt")
    print("  confusion_matrix_logistic_regression.jpg, confusion_matrix_random_forest.jpg")


if __name__ == "__main__":
    main()
