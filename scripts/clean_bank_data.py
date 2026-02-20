"""
Step 3, 4 & 5: Clean, impute and engineer features for the bank dataset.
Step 3: Remove duplicates, replace "unknown" with NaN, convert y: yes→1, no→0
Step 4: Numeric → mean, categorical → mode
Step 5: Feature engineering (age_group, campaign_ratio, previous_contact, duration_level)
Step 6: Run prepare_modeling_data.py for one-hot encode + StandardScaler.

Usage:
  python scripts/clean_bank_data.py                    # Clean bank-full.csv → bank_cleaned.csv
  python scripts/clean_bank_data.py --input X --output Y # Custom paths
"""

import argparse
import os
import pandas as pd
import numpy as np

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_INPUT = os.path.join(PROJECT_ROOT, "data", "bank-full.csv")
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "data", "bank_cleaned.csv")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps."""
    df = df.copy()

    # 1. Remove duplicates
    n_before = len(df)
    df = df.drop_duplicates()
    n_removed = n_before - len(df)
    print(f"  Removed {n_removed} duplicate rows")

    # 2. Replace "unknown" with NaN (case-insensitive)
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == "string":
            mask = df[col].astype(str).str.strip().str.lower() == "unknown"
            if mask.any():
                df.loc[mask, col] = np.nan
                print(f"  Replaced {mask.sum()} 'unknown' → NaN in column '{col}'")

    # 3. Convert target y: yes → 1, no → 0
    if "y" in df.columns:
        df["y"] = df["y"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
        print(f"  Converted target 'y': yes → 1, no → 0")

    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Step 4: Numeric → mean, categorical → mode."""
    df = df.copy()

    for col in df.columns:
        if col == "y":
            continue  # Skip target
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isna().any():
                fill_val = df[col].mean()
                n_filled = df[col].isna().sum()
                df[col] = df[col].fillna(fill_val)
                print(f"  Filled {n_filled} NaN in '{col}' with mean ({fill_val:.4f})")
        else:
            if df[col].isna().any():
                mode_val = df[col].mode()
                fill_val = mode_val.iloc[0] if len(mode_val) else "Unknown"
                n_filled = df[col].isna().sum()
                df[col] = df[col].fillna(fill_val)
                print(f"  Filled {n_filled} NaN in '{col}' with mode ('{fill_val}')")

    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Step 5: Create meaningful derived features."""
    df = df.copy()

    # age_group: young (<30), adult (30-45), middle (45-60), senior (60+)
    if "age" in df.columns:
        bins = [0, 30, 45, 60, 120]
        labels = ["young", "adult", "middle", "senior"]
        df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels, include_lowest=True).astype(str)

    # campaign_ratio = duration / (campaign+1) — contact efficiency
    if "duration" in df.columns and "campaign" in df.columns:
        df["campaign_ratio"] = df["duration"] / (df["campaign"] + 1)

    # previous_contact = 1 if contacted before, else 0
    if "previous" in df.columns:
        df["previous_contact"] = (df["previous"] > 0).astype(int)

    # duration_level: low/medium/high — based on call duration tertiles
    if "duration" in df.columns:
        tertiles = df["duration"].quantile([1 / 3, 2 / 3]).values
        df["duration_level"] = pd.cut(
            df["duration"],
            bins=[-np.inf, tertiles[0], tertiles[1], np.inf],
            labels=["low", "medium", "high"],
        ).astype(str)

    print("  Added: age_group, campaign_ratio, previous_contact, duration_level")
    return df


def main():
    parser = argparse.ArgumentParser(description="Step 3–5: Clean, impute and engineer bank data")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Input CSV path")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output CSV path")
    args = parser.parse_args()

    print("Loading data...")
    df = pd.read_csv(args.input, sep=";")
    print(f"  Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\nStep 3: Cleaning...")
    df = clean_data(df)

    print("\nStep 4: Filling missing values...")
    df = impute_missing(df)

    print("\nStep 5: Feature engineering...")
    df = feature_engineering(df)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, sep=";", index=False)
    print(f"\nSaved cleaned data to {args.output}")
    print(f"  Final shape: {df.shape[0]} rows, {df.shape[1]} columns")
    if "y" in df.columns:
        print(f"  Target distribution:\n{df['y'].value_counts()}")


if __name__ == "__main__":
    main()
