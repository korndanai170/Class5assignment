"""
Tabular Classification Inference Script
Loads latest trained model and evaluates on saved holdout test split
Reference: Adapted from class5inference.py
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import glob

MODEL_DIR = 'model_outputs'
RESULTS_DIR = 'model_outputs/results'

def load_latest_artifact_dir(model_dir='model_outputs'):
    artifact_dirs = glob.glob(os.path.join(model_dir, "artifacts_*"))
    if not artifact_dirs:
        raise FileNotFoundError(f"No artifacts found in {model_dir}")
    latest_artifact_dir = max(artifact_dirs, key=os.path.getmtime)
    return latest_artifact_dir

def load_artifacts(artifact_dir):
    metadata_path = os.path.join(artifact_dir, "metadata.json")
    x_test_path = os.path.join(artifact_dir, "X_test.npy")
    y_test_path = os.path.join(artifact_dir, "y_test.npy")
    model_path = os.path.join(artifact_dir, "model.pkl")

    if not (os.path.exists(metadata_path) and os.path.exists(x_test_path) and os.path.exists(y_test_path) and os.path.exists(model_path)):
        raise FileNotFoundError(f"Missing files in artifact dir: {artifact_dir}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)
    threshold = float(metadata.get("threshold", 0.5))
    split_description = metadata.get("split", "test set")
    feature_columns = metadata.get("feature_columns")

    return model, X_test, y_test, threshold, split_description, feature_columns

def main():
    print("=" * 60)
    print("Tabular Classification Inference Script")
    print("=" * 60)

    try:
        artifact_dir = load_latest_artifact_dir(MODEL_DIR)
        print(f"Loading artifacts from: {artifact_dir}")
        model, X_test, y_true, threshold, split_description, feature_columns = load_artifacts(artifact_dir)
    except Exception as e:
        print(f"Error loading model/artifacts: {e}")
        return

    print("\nRunning predictions...")
    if feature_columns:
        X_test_input = pd.DataFrame(X_test, columns=feature_columns)
    else:
        X_test_input = X_test
    y_pred_probs = model.predict_proba(X_test_input)[:, 1]
    y_pred = (y_pred_probs > threshold).astype(int).flatten()

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'f1_score': (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn
    }

    print("\n" + "=" * 60)
    print("Evaluation Results:")
    print("-" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print("=" * 60)

    print("\nClassification Report:")
    class_report = classification_report(y_true, y_pred, target_names=['Not Taken', 'Taken'])
    print(class_report)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'inference_metrics.csv'), index=False)

    cm_df = pd.DataFrame(
        cm,
        index=['Not Taken', 'Taken'],
        columns=['Not Taken', 'Taken']
    )
    cm_df.to_csv(os.path.join(RESULTS_DIR, 'inference_confusion_matrix.csv'))

    predictions_df = pd.DataFrame({
        'y_true': y_true.values if hasattr(y_true, 'values') else y_true,
        'y_pred': y_pred,
        'y_pred_prob': y_pred_probs.flatten()
    })
    predictions_df.to_csv(os.path.join(RESULTS_DIR, 'inference_predictions.csv'), index=False)

    report_path = os.path.join(RESULTS_DIR, 'evaluation_results.txt')
    report_lines = [
        f"Model evaluation ({split_description})",
        "==============================================",
        f"Threshold: {threshold:.3f}",
        f"Accuracy:  {metrics['accuracy']:.4f}",
        f"Precision: {metrics['precision']:.4f}",
        f"Recall:    {metrics['recall']:.4f}",
        f"F1-Score:  {metrics['f1_score']:.4f}",
        "",
        "Confusion Matrix:",
        f"{cm}",
        "",
        class_report
    ]
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))

    print(f"\nSaved data outputs to: {RESULTS_DIR}")
    print(f"Saved text report to: {report_path}")

if __name__ == "__main__":
    main()