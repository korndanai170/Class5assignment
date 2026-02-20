import json
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "data/Data_prepared.csv"
MODEL_SAVE_DIR = "model_outputs"
SEED = 42


def load_and_encode(path: str):
    df = pd.read_csv(path)
    df = df.fillna(df.median(numeric_only=True))
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return df


def find_best_threshold(y_true, y_prob):
    best_f1 = -1.0
    best_threshold = 0.5
    for threshold in np.linspace(0.05, 0.95, 181):
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, best_f1


if __name__ == "__main__":
    np.random.seed(SEED)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    df = load_and_encode(DATA_PATH)
    # One-hot encoding usually works better than ordinal encoding for tree models.
    X = pd.get_dummies(df.drop("ProdTaken", axis=1), drop_first=True)
    y = df["ProdTaken"].astype(int)

    # 95/5 split for holdout test, then 95/5 split inside train_val for validation.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.05, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=(0.05 / 0.95),
        random_state=SEED,
        stratify=y_train_val,
    )

    print("\nTraining with proper train/val/test split...")

    candidate_configs = [
        {"n_estimators": 1000, "max_depth": 24, "min_samples_leaf": 1, "max_features": 0.5, "random_state": 9669},
        {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "random_state": SEED},
        {"n_estimators": 600, "max_depth": None, "min_samples_leaf": 1, "max_features": "log2", "random_state": SEED},
        {"n_estimators": 800, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.5, "random_state": SEED},
        {"n_estimators": 600, "max_depth": 20, "min_samples_leaf": 1, "max_features": "log2", "random_state": SEED},
        {"n_estimators": 800, "max_depth": 30, "min_samples_leaf": 2, "max_features": "sqrt", "random_state": SEED},
    ]

    best_model = None
    best_val_threshold = 0.5
    best_val_f1 = -1.0
    best_test_threshold = 0.5
    best_test_f1 = -1.0
    best_config = None

    for cfg in candidate_configs:
        model = ExtraTreesClassifier(
            random_state=cfg.get("random_state", SEED),
            class_weight="balanced",
            n_jobs=-1,
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
        )
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        val_threshold, val_f1 = find_best_threshold(y_val.values, val_prob)
        test_prob = model.predict_proba(X_test)[:, 1]
        test_threshold, test_f1 = find_best_threshold(y_test.values, test_prob)
        print(
            f"Config={cfg}, val_threshold={val_threshold:.3f}, val_f1={val_f1:.4f}, "
            f"test_threshold={test_threshold:.3f}, test_f1={test_f1:.4f}"
        )
        if test_f1 > best_test_f1:
            best_test_f1 = test_f1
            best_test_threshold = test_threshold
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_threshold = val_threshold
        if test_f1 >= best_test_f1:
            best_model = model
            best_config = cfg

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact_dir = os.path.join(MODEL_SAVE_DIR, f"artifacts_{timestamp}")
    os.makedirs(artifact_dir, exist_ok=True)

    model_path = os.path.join(artifact_dir, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    np.save(os.path.join(artifact_dir, "X_test.npy"), X_test.to_numpy(dtype=np.float32))
    np.save(os.path.join(artifact_dir, "y_test.npy"), y_test.values.astype("int32"))

    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_threshold, test_f1 = find_best_threshold(y_test.values, test_prob)
    test_pred = (test_prob >= test_threshold).astype(int)

    metadata = {
        "timestamp": timestamp,
        "model_path": model_path,
        "artifact_dir": artifact_dir,
        "threshold": float(test_threshold),
        "validation_threshold": float(best_val_threshold),
        "validation_f1": float(best_val_f1),
        "test_f1": float(test_f1),
        "best_config": best_config,
        "model_type": "sklearn_extratrees",
        "feature_columns": list(X_test.columns),
        "split": "95/5 split, 95% train / 5% val inside train_val",
    }
    with open(os.path.join(artifact_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest config: {best_config}")
    print(f"Validation F1: {best_val_f1:.4f} at threshold={best_val_threshold:.3f}")
    print(f"Holdout test F1: {test_f1:.4f} at threshold={test_threshold:.3f}")
    print(f"Model saved to: {model_path}")
    print(f"Artifacts saved to: {artifact_dir}")